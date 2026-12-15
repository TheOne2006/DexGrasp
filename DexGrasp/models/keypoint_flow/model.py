"""Conditional Transformer for single poses and joint three-stage generation."""
import torch
from torch import nn

from ..shared.conditioning import EncodedCondition, direction_geometry, scene_inputs, time_embedding
from ..shared.geometry_encoder import GeometryEncoder, cache_fps_indices
from ..shared.transformer import ConditionalBlock, recompute_block


class KeypointModel(nn.Module):
    def __init__(self, cfg, method='fm', *, encoder_factory=GeometryEncoder):
        super().__init__()
        if method not in ('fm', 'flowmap'):
            raise ValueError('method must be fm or flowmap')
        self.cfg, self.method = cfg, method
        self.object_encoder = encoder_factory(cfg)
        self.scene_encoder = encoder_factory(cfg) if cfg.use_scene and not cfg.shared_scene_backbone else None
        self.gap = nn.Sequential(nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, cfg.width)) if cfg.use_gap else None
        self.direction_embedding = (nn.Sequential(nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, cfg.width))
                                    if cfg.direction_adaln else None)
        self.time = nn.Sequential(nn.Linear(128 if method == 'fm' else 256, cfg.width),
                                  nn.SiLU(), nn.Linear(cfg.width, cfg.width))
        self.embed = nn.Sequential(nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, cfg.width))
        self.ids = nn.Embedding(cfg.keypoints, cfg.width)
        self.stage_ids = nn.Embedding(cfg.stages, cfg.width) if cfg.stages == 3 else None
        self.blocks = nn.ModuleList(ConditionalBlock(cfg, i) for i in range(cfg.depth))
        self.checkpoint_transformer_blocks = 0
        self.reuse_block_condition = 'none'
        self.bf16_residual = False
        self.pack_saved_activations = False
        self.device_input_checks = False
        self.joint_kv_group = 0
        self.repeated_indices = frozenset(i for i in cfg.block_order if cfg.block_order.count(i) > 1)
        heads = [nn.Sequential(nn.LayerNorm(cfg.width), nn.Linear(cfg.width, 3)) for _ in range(cfg.stages)]
        self.head = heads[0] if cfg.stages == 1 else nn.ModuleList(heads)

    def check_values(self, predicate, message):
        if self.training and self.device_input_checks and predicate.is_cuda:
            torch._assert_async(predicate,message)
        elif not predicate:
            raise ValueError(message)

    def feature_encoders(self):
        return (self.object_encoder, self.scene_encoder) if self.scene_encoder is not None else (self.object_encoder,)

    @torch.no_grad()
    def cache_condition_indices(self, condition):
        cache_fps_indices(condition, 'object', self.cfg.tokens)
        if self.cfg.use_scene and ('scene_points' in condition or not self.cfg.optional_environment):
            cache_fps_indices(condition, 'scene', self.cfg.tokens)

    def encode(self, condition, *, cache_kv=False):
        if cache_kv and (self.training or torch.is_grad_enabled()):
            raise ValueError('K/V caching is inference-only; call eval() under no_grad')
        cached_voxels = 'voxel_coordinates' in condition
        required = set(self.cfg.condition_keys)
        if self.cfg.optional_environment:
            required.discard('scene_points')
            if 'scene_mask' in condition:
                raise ValueError('optional environment expects pure environment points without a scene_mask')
        if cached_voxels:
            if self.cfg.use_scene and not self.cfg.shared_scene_backbone:
                raise ValueError('joint cached voxels require a shared scene backbone')
            required -= {'object_points', 'scene_points', 'scene_mask'}
            required.update(('voxel_coordinates', 'voxel_features', 'token_centers', 'token_voxel_rows'))
        if self.cfg.optional_grasp_conditions:
            required -= {'grasp_direction_cmd', self.cfg.depth_key}
        missing = required - condition.keys()
        if missing:
            raise ValueError(f'missing model conditions: {sorted(missing)}')
        b = len(condition['token_centers' if cached_voxels else 'object_points'])
        if not cached_voxels:
            obj = condition['object_points']
            if obj.shape != (b, 1024, 3):
                raise ValueError('invalid object dimensions')
            if self.cfg.use_scene and 'scene_points' in condition:
                scene, mask = scene_inputs(condition, b, environment_only=self.cfg.optional_environment)
        for key in self.cfg.condition_keys:
            if key in condition and key not in ('scene_points','scene_mask'):
                self.check_values(torch.isfinite(condition[key]).all(), 'conditions must be finite')
        direction_visible = depth_visible = None
        if self.cfg.optional_grasp_conditions:
            reference = condition['token_centers' if cached_voxels else 'object_points']
            # Bits 0 and 1 indicate direction and depth respectively.
            mode = condition.get('grasp_condition_mode')
            if mode is None:
                present = int('grasp_direction_cmd' in condition) + 2 * int(self.cfg.depth_key in condition)
                mode = torch.full((b,), present, dtype=torch.long, device=reference.device)
            if mode.shape != (b,) or mode.dtype != torch.long or ((mode < 0) | (mode > 3)).any():
                raise ValueError('invalid grasp condition mode')
            direction_visible = (mode & 1).bool()
            depth_visible = (mode & 2).bool()
            condition = dict(condition)
            if 'grasp_direction_cmd' not in condition:
                if direction_visible.any():
                    raise ValueError('missing visible grasp direction')
                condition['grasp_direction_cmd'] = reference.new_tensor((0., 0., 1.)).expand(b, 3)
            if self.cfg.depth_key not in condition:
                if depth_visible.any():
                    raise ValueError('missing visible grasp depth')
                condition[self.cfg.depth_key] = reference.new_zeros(b, 1)
        if self.cfg.use_gap:
            gap = condition[self.cfg.depth_key]
            if gap.shape != (b, 1):
                raise ValueError(f'{self.cfg.depth_key} must be nonnegative with shape [B,1]')
            self.check_values((gap >= 0).all(), f'{self.cfg.depth_key} must be nonnegative with shape [B,1]')
        direction = None
        if self.cfg.geometry_bias or self.cfg.direction_adaln:
            direction = condition['grasp_direction_cmd']
            if direction.shape != (b, 3):
                raise ValueError('grasp direction must have shape [B,3]')
            norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
            self.check_values((norm>1e-8).all(),'grasp direction must be nonzero')
            direction = direction / norm
        if cached_voxels:
            counts = (1, 2) if self.cfg.optional_environment else (1 + int(self.cfg.use_scene),)
            if condition['token_centers'].shape[1] not in {n * self.cfg.tokens for n in counts}:
                raise ValueError('cached token count does not match the geometry branches')
            geometry, positions = self.object_encoder.encode_voxels(condition)
            tokens, centers = geometry.split(self.cfg.tokens, 1), positions.split(self.cfg.tokens, 1)
        else:
            object_options = {'indices': condition['object_fps_indices']} if 'object_fps_indices' in condition else {}
            object_mask = torch.ones_like(obj[..., 0])
            if self.cfg.shared_scene_backbone and 'scene_points' in condition:
                combined_tokens, combined_centers = self.object_encoder(
                    obj, object_mask, scene_points=scene, scene_mask=mask,
                    scene_indices=condition.get('scene_fps_indices'), **object_options)
                tokens = combined_tokens.split(self.cfg.tokens, dim=1)
                centers = combined_centers.split(self.cfg.tokens, dim=1)
            else:
                go, co = self.object_encoder(obj, object_mask, **object_options)
                tokens, centers = (go,), (co,)
                if self.scene_encoder is not None:
                    scene_options = {'indices': condition['scene_fps_indices']} if 'scene_fps_indices' in condition else {}
                    gs, cs = self.scene_encoder(scene, mask, **scene_options)
                    tokens, centers = (go, gs), (co, cs)
        kv = tuple(block.prepare_kv(tokens) for block in self.blocks) if cache_kv else None
        gap_embedding = self.gap(gap / self.cfg.hand_reference_length_m) if self.cfg.use_gap else None
        direction_embedding = self.direction_embedding(direction) if self.cfg.direction_adaln else None
        if depth_visible is not None:
            gap_embedding = gap_embedding * depth_visible[:, None]
        scene_visible = condition.get('scene_visible')
        if scene_visible is not None and not (cached_voxels and self.cfg.optional_environment
                and len(tokens) == 2 and scene_visible.shape == (b,) and scene_visible.dtype == torch.bool):
            raise ValueError('per-row scene dropout requires paired cached geometry and a boolean mask')
        return EncodedCondition(tokens, centers, gap_embedding, direction, kv, direction_embedding,
                                direction_visible, scene_visible)

    def features(self, state, time_start, condition, time_end=None, *, all_loops=False):
        if state.shape != (len(state), *self.cfg.state_shape) or time_start.shape != (len(state),):
            raise ValueError('invalid keypoint state or time shape')
        if self.method == 'fm' and time_end is not None:
            raise ValueError('FM takes one time; FlowMap takes a time pair')
        if self.method == 'flowmap' and (time_end is None or time_end.shape != time_start.shape):
            raise ValueError('FlowMap requires matching start/end times')
        self.check_values(((time_start>=0)&(time_start<=1)).all(),'start time must be in [0,1]')
        if time_end is not None and (not torch.isfinite(time_end).all() or ((time_end < time_start) | (time_end > 1)).any()):
            raise ValueError('FlowMap requires 0 <= start <= end <= 1')
        times = time_embedding(time_start)
        if self.method == 'flowmap':
            times = torch.cat((times, time_embedding(time_end)), -1)
        global_condition = self.time(times)
        x = self.embed(state) + self.ids.weight[None]
        positions = state
        if self.stage_ids is not None:
            x = (x + self.stage_ids.weight[:, None, :]).flatten(1, 2)
            positions = state[:, 1] if self.cfg.geometry_source == 'grasp' else state.flatten(1, 2)
        if self.training and self.bf16_residual and x.is_cuda and torch.is_autocast_enabled('cuda'):
            x = x.bfloat16()
        geometry = (tuple(direction_geometry(positions, c, condition.direction) for c in condition.centers)
                    if self.cfg.geometry_bias else ())
        shared = {}
        prepared_kv = condition.kv
        if (self.training and self.joint_kv_group and prepared_kv is None
                and len(condition.tokens) == 1 and not self.cfg.use_scene):
            from ..backends.grouped_kv import prepare_object_kv
            prepared_kv = prepare_object_kv(self.blocks, condition.tokens[0], self.joint_kv_group)

        def apply_block(hidden, i, depth):
            block = self.blocks[i]
            kv = None if prepared_kv is None else prepared_kv[i]
            bias = None
            if (self.training and self.reuse_block_condition != 'none' and i in self.repeated_indices
                    and condition.kv is None):
                if i not in shared:
                    prepared = (tuple(block.attention_bias(j, geometry, condition.direction_visible)
                                      for j in range(min(len(block.biases), len(geometry))))
                                if self.reuse_block_condition == 'kv_bias' and block.biases else None)
                    shared[i] = block.prepare_kv(condition.tokens) if kv is None else kv, prepared
                kv, bias = shared[i]
            if (depth < self.checkpoint_transformer_blocks and self.training and torch.is_grad_enabled()
                    and condition.kv is None):
                return recompute_block(block, hidden, global_condition, condition.tokens, geometry,
                                       condition.gap_embedding, condition.direction_embedding, condition.direction_visible,
                                       kv, bias, condition.scene_visible)
            if self.training and self.pack_saved_activations and torch.is_grad_enabled():
                from ..backends.saved_activation import packed_saved_activations
                with packed_saved_activations():
                    return block(hidden, global_condition, condition.tokens, geometry, kv,
                                 condition.gap_embedding, condition.direction_embedding, condition.direction_visible,
                                 bias, condition.scene_visible)
            return block(hidden, global_condition, condition.tokens, geometry,
                         kv, condition.gap_embedding, condition.direction_embedding, condition.direction_visible,
                         bias, condition.scene_visible)

        order = self.cfg.block_order
        intermediate = []
        for depth, i in enumerate(order):
            x = apply_block(x, i, depth)
            if all_loops and i == self.cfg.depth - 2 and depth < len(order) - 2:
                # Decode early exits without feeding the coda back into the recurrence.
                intermediate.append(apply_block(x, order[-1], len(order) - 1))
        return (*intermediate, x) if all_loops else x

    def readout(self, x):
        if self.stage_ids is None:
            return self.head(x)
        stages = x.split(self.cfg.keypoints, dim=1)
        return torch.stack([head(tokens) for head, tokens in zip(self.head, stages)], dim=1)

    def forward(self, state, time_start, condition, time_end=None, *, all_loops=False):
        if all_loops and (self.method != 'fm' or self.cfg.core_repeats < 2 or self.cfg.repeat_middle_pair):
            raise ValueError('intermediate velocity predictions require a recurrent FM model')
        x = self.features(state, time_start, condition, time_end, all_loops=all_loops)
        if all_loops:
            return tuple(self.readout(exit_state) for exit_state in x)
        value = self.readout(x)
        if self.method == 'flowmap':
            # Accumulate coordinates in FP32 even under BF16 autocast.
            interval = (time_end - time_start).view(-1, *([1] * (state.ndim - 1)))
            value = state.float() + interval * value.float()
        return value
