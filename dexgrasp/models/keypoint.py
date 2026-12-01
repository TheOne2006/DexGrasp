"""Conditional Transformer for single poses and joint three-stage generation."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .encoders import GeometryEncoder, farthest_point_indices


def time_embedding(t, width=128):
    freq = torch.exp(-math.log(10000) * torch.arange(width // 2, device=t.device) / (width // 2))
    phase = t.float()[:, None] * freq[None] * 1000
    return torch.cat((phase.sin(), phase.cos()), -1)


def direction_geometry(state, centers, direction):
    """Compute once per forward, in FP32 even when attention uses BF16."""
    r = centers.float()[:, None] - state.float()[:, :, None]
    d = direction.float()[:, None, None]
    s = (r * d).sum(-1, keepdim=True)
    rho = torch.linalg.vector_norm(r - s * d, dim=-1, keepdim=True)
    return torch.cat((s, rho), -1)


def centered_attention(q, k, v):
    """Short self-attention with explicit FP32 probabilities and backward.

    Subtracting the mean key is a softmax-invariant row shift. It removes
    the large common logit offset without normalizing or clipping learned Q/K.
    Keeping probabilities avoids flash backward's reconstruction from FP32 LSE.
    Differentiating through centering also enforces the zero-sum key gradient.
    Callers select IEEE FP32 matmul rather than TF32 for this backend.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        qf, kf, vf = q.to(dtype), k.to(dtype), v.to(dtype)
        kf = kf - kf.mean(dim=-2, keepdim=True)
        logits = (qf * (q.shape[-1] ** -0.5)) @ kf.transpose(-1, -2)
        probabilities = logits.softmax(dim=-1)
        return (probabilities @ vf).to(q.dtype)


class Attention(nn.Module):
    def __init__(self, width, heads, backend='auto', *, exclusive=False):
        super().__init__()
        self.heads = heads
        self.backend = backend
        self.exclusive = exclusive
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def project_kv(self, tokens):
        k, v = self.key_value(tokens).chunk(2, -1)
        return self.split(k), self.split(v)

    def forward(self, query, tokens=None, bias=None, kv=None):
        q = self.split(self.query(query))
        k, v = self.project_kv(tokens) if kv is None else kv
        if bias is not None:
            bias = bias.to(q.dtype)
        # PyTorch chooses a supported SDPA kernel; additive per-head bias stays differentiable.
        if self.backend == 'centered_fp32':
            if bias is not None:
                raise ValueError('centered_fp32 is for unbiased self-attention')
            value = centered_attention(q, k, v)
        else:
            value = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0)
        if self.exclusive:
            # Project each hand token's head output off its own value direction (Looped-DiT, eq. 6).
            unit = F.normalize(v.float(), dim=-1, eps=1e-6)
            output = value.float()
            value = (output - (output * unit).sum(-1, keepdim=True) * unit).to(value.dtype)
        return self.output(value.transpose(1, 2).flatten(2))


class ConditionalBlock(nn.Module):
    def __init__(self, cfg, layer_index=0, *, ffn_ratio=4):
        super().__init__()
        w = cfg.width
        branches = 2 if cfg.use_scene else 1
        self.conditions = cfg.block_conditions[layer_index]
        self.norms = nn.ModuleList(nn.LayerNorm(w) for _ in range(branches+2))
        self.modulations = nn.ModuleList(nn.Sequential(nn.SiLU(), nn.Linear(w, 3*w))
                                         for _ in range(branches+2)) if self.conditions.adaln else None
        self.self_attention = Attention(w, cfg.heads, cfg.self_attention_backend,
                                        exclusive=cfg.loop_xsa and 0 < layer_index < cfg.depth - 1)
        self.cross = nn.ModuleList(Attention(w, cfg.heads) for _ in range(branches))
        self.context_norms = nn.ModuleList(nn.LayerNorm(w) for _ in range(branches))
        self.biases = nn.ModuleList(nn.Sequential(nn.Linear(2, 64), nn.SiLU(),
                                                 nn.Linear(64, cfg.heads))
                                   for _ in range(branches if self.conditions.geometry_bias else 0))
        self.ffn = nn.Sequential(nn.Linear(w, ffn_ratio*w), nn.GELU(), nn.Linear(ffn_ratio*w, w))
        self.checkpoint_direction_bias = False
        self.bias_scale = cfg.geometry_bias_scale
        self.bias_repeats = cfg.stages if cfg.geometry_source == 'grasp' else 1

    def modulate(self, x, condition, i):
        if self.modulations is None:
            return self.norms[i](x), 1.0
        gamma, beta, gate = self.modulations[i](condition).chunk(3, -1)
        u = (1 + gamma[:, None]) * self.norms[i](x) + beta[:, None]
        return u, gate[:, None]

    def prepare_kv(self, tokens):
        return tuple(attn.project_kv(norm(g)) for attn, norm, g in
                     zip(self.cross, self.context_norms, tokens))

    def forward(self, x, condition, tokens, geometry, kv=None, gap_embedding=None, direction_embedding=None):
        if self.conditions.depth and gap_embedding is not None:
            condition = gap_embedding + condition
        if self.conditions.direction_adaln and direction_embedding is not None:
            condition = condition + direction_embedding
        if self.modulations is None:
            # Plain pre-LN ablation: keep FM time and any selected depth as additive inputs.
            x = x + condition[:, None]
        u, gate = self.modulate(x, condition, 0)
        x = x + gate * self.self_attention(u, u)
        for i in range(len(self.cross)):
            u, gate = self.modulate(x, condition, i+1)
            bias = None
            if self.biases:
                value = (checkpoint(self.biases[i], geometry[i], use_reentrant=False, preserve_rng_state=False)
                         if self.checkpoint_direction_bias and self.training and torch.is_grad_enabled()
                         else self.biases[i](geometry[i]))
                if self.bias_scale != 1.0:
                    value = value * self.bias_scale
                bias = value.permute(0, 3, 1, 2)
                if self.bias_repeats > 1:
                    bias = bias.repeat(1, 1, self.bias_repeats, 1)
            memory = self.context_norms[i](tokens[i]) if kv is None else None
            x = x + gate * self.cross[i](u, memory, bias, None if kv is None else kv[i])
        u, gate = self.modulate(x, condition, len(self.cross)+1)
        return x + gate * self.ffn(u)


@dataclass
class EncodedCondition:
    tokens: tuple
    centers: tuple
    gap_embedding: torch.Tensor | None
    direction: torch.Tensor | None
    kv: tuple | None = None
    direction_embedding: torch.Tensor | None = None


def recompute_block(block, x, time, tokens, geometry, gap, direction):
    # Reentrant checkpointing records gradients for top-level tensor arguments.
    # Keep both encoder memories and any differentiable geometry in that list.
    branches = len(tokens)
    def forward(x, time, gap, direction, *memory):
        return block(x, time, memory[:branches], memory[branches:], None, gap, direction)
    return checkpoint(forward, x, time, gap, direction, *tokens, *geometry,
                      use_reentrant=True, preserve_rng_state=False)


def scene_inputs(condition, batch_size):
    if 'scene_points' not in condition or 'scene_mask' not in condition:
        raise ValueError('scene conditioning requires scene_points and scene_mask')
    scene, mask = condition['scene_points'], condition['scene_mask']
    if scene.shape != (batch_size, 2048, 3) or mask.shape != (batch_size, 2048):
        raise ValueError('expected scene_points[B,2048,3] and scene_mask[B,2048]')
    if not torch.isfinite(scene).all():
        raise ValueError('scene_points must be finite')
    if not ((mask == 0) | (mask == 1)).all() or not (mask.sum(-1) == 512).all():
        raise ValueError('scene_mask must contain exactly 512 target points')
    return scene, mask


@torch.no_grad()
def cache_fps_indices(condition, prefix, count):
    points = condition[prefix + '_points']
    condition[prefix + '_fps_indices'] = torch.cat([
        farthest_point_indices(chunk, count) for chunk in points.split(128)])


class KeypointModel(nn.Module):
    def __init__(self, cfg, method='fm', *, encoder_factory=GeometryEncoder):
        super().__init__()
        if method not in ('fm', 'flowmap'):
            raise ValueError('method must be fm or flowmap')
        self.cfg, self.method = cfg, method
        self.object_encoder = encoder_factory(cfg)
        self.scene_encoder = encoder_factory(cfg) if cfg.use_scene else None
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
        heads = [nn.Sequential(nn.LayerNorm(cfg.width), nn.Linear(cfg.width, 3)) for _ in range(cfg.stages)]
        self.head = heads[0] if cfg.stages == 1 else nn.ModuleList(heads)

    def feature_encoders(self):
        return (self.object_encoder, self.scene_encoder) if self.cfg.use_scene else (self.object_encoder,)

    @torch.no_grad()
    def cache_condition_indices(self, condition):
        for prefix in (('object', 'scene') if self.cfg.use_scene else ('object',)):
            cache_fps_indices(condition, prefix, self.cfg.tokens)

    def encode(self, condition, *, cache_kv=False):
        if cache_kv and (self.training or torch.is_grad_enabled()):
            raise ValueError('K/V caching is inference-only; call eval() under no_grad')
        missing = set(self.cfg.condition_keys) - condition.keys()
        if missing:
            raise ValueError(f'missing model conditions: {sorted(missing)}')
        obj = condition['object_points']
        b = len(obj)
        if obj.shape != (b, 1024, 3):
            raise ValueError('invalid object dimensions')
        if not all(torch.isfinite(condition[k]).all() for k in self.cfg.condition_keys if k not in ('scene_points', 'scene_mask')):
            raise ValueError('conditions must be finite')
        if self.cfg.use_scene:
            scene, mask = scene_inputs(condition, b)
        if self.cfg.use_gap:
            gap = condition[self.cfg.depth_key]
            if gap.shape != (b, 1) or (gap < 0).any():
                raise ValueError(f'{self.cfg.depth_key} must be nonnegative with shape [B,1]')
        direction = None
        if self.cfg.geometry_bias or self.cfg.direction_adaln:
            direction = condition['grasp_direction_cmd']
            if direction.shape != (b, 3):
                raise ValueError('grasp direction must have shape [B,3]')
            norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
            if (norm <= 1e-8).any():
                raise ValueError('grasp direction must be nonzero')
            direction = direction / norm
        object_options = {'indices': condition['object_fps_indices']} if 'object_fps_indices' in condition else {}
        go, co = self.object_encoder(obj, torch.ones_like(obj[..., 0]), **object_options)
        tokens, centers = (go,), (co,)
        if self.cfg.use_scene:
            scene_options = {'indices': condition['scene_fps_indices']} if 'scene_fps_indices' in condition else {}
            gs, cs = self.scene_encoder(scene, mask, **scene_options)
            tokens, centers = (go, gs), (co, cs)
        kv = tuple(block.prepare_kv(tokens) for block in self.blocks) if cache_kv else None
        gap_embedding = self.gap(gap / self.cfg.hand_reference_length_m) if self.cfg.use_gap else None
        direction_embedding = self.direction_embedding(direction) if self.cfg.direction_adaln else None
        return EncodedCondition(tokens, centers, gap_embedding, direction, kv, direction_embedding)

    def features(self, state, time_start, condition, time_end=None, *, all_loops=False):
        if state.shape != (len(state), *self.cfg.state_shape) or time_start.shape != (len(state),):
            raise ValueError('invalid keypoint state or time shape')
        if self.method == 'fm' and time_end is not None:
            raise ValueError('FM takes one time; FlowMap takes a time pair')
        if self.method == 'flowmap' and (time_end is None or time_end.shape != time_start.shape):
            raise ValueError('FlowMap requires matching start/end times')
        if not torch.isfinite(time_start).all() or ((time_start < 0) | (time_start > 1)).any():
            raise ValueError('start time must be in [0,1]')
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
        geometry = (tuple(direction_geometry(positions, c, condition.direction) for c in condition.centers)
                    if self.cfg.geometry_bias else ())
        def apply_block(hidden, i, depth):
            block = self.blocks[i]
            if (depth < self.checkpoint_transformer_blocks and self.training and torch.is_grad_enabled()
                    and condition.kv is None):
                return recompute_block(block, hidden, global_condition, condition.tokens, geometry,
                                       condition.gap_embedding, condition.direction_embedding)
            return block(hidden, global_condition, condition.tokens, geometry,
                         None if condition.kv is None else condition.kv[i],
                         condition.gap_embedding, condition.direction_embedding)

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
