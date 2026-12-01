"""Frozen single-grasp FM with independently parameterized approach and squeeze flows."""
import torch
from torch import nn

from ..keypoint_flow.config import ModelConfig
from ..keypoint_flow.model import KeypointModel
from ..shared.conditioning import scene_inputs, time_embedding
from ..shared.geometry_encoder import GeometryEncoder, cache_fps_indices
from ..shared.transformer import ConditionalBlock


class ResidualFM(nn.Module):
    def __init__(self, parent_width, cfg):
        super().__init__()
        width = cfg.width
        self.state = nn.Linear(6, width)
        self.grasp = nn.Linear(parent_width, width)
        self.object = nn.Linear(parent_width, width)
        self.ids = nn.Embedding(cfg.keypoints, width)
        self.time = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(ConditionalBlock(cfg, i, ffn_ratio=2) for i in range(cfg.depth))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 3))

    def prepare(self, hidden, tokens, cache_kv):
        memory = (self.object(tokens),)
        kv = [block.prepare_kv(memory) if cache_kv else None for block in self.blocks]
        return self.grasp(hidden) + self.ids.weight, memory, kv

    def forward(self, state, time, grasp, features):
        aligned, memory, kv = features
        x = self.state(torch.cat((state, grasp), dim=-1)) + aligned
        t = self.time(time_embedding(time))
        for block, cache in zip(self.blocks, kv):
            x = block(x, t, memory, (), kv=cache)
        return self.head(x)


class FrozenResidualModel(nn.Module):
    def __init__(self, cfg, method='fm', *, encoder_factory=GeometryEncoder):
        super().__init__()
        if method != 'fm':
            raise ValueError('dual residual heads use FM')
        self.cfg, self.method = cfg, method
        branch = ModelConfig(depth=cfg.residual_depth, width=cfg.residual_width,
                             heads=cfg.residual_heads, conditioning={},
                             self_attention_backend=cfg.residual_self_attention_backend)
        self.grasp = KeypointModel(cfg.parent, method, encoder_factory=encoder_factory).requires_grad_(False).eval()
        self.scene_encoder = encoder_factory(cfg.parent) if cfg.scene_conditioning else None
        self.pregrasp = ResidualFM(cfg.parent.width, branch)
        self.squeeze = ResidualFM(cfg.parent.width, branch)

    def train(self, mode=True):
        super().train(mode)
        self.grasp.eval()
        return self

    def feature_encoders(self):
        encoders = self.grasp.feature_encoders()
        return encoders if self.scene_encoder is None else (*encoders, self.scene_encoder)

    def cache_condition_indices(self, condition):
        self.grasp.cache_condition_indices(condition)
        if self.scene_encoder is not None:
            cache_fps_indices(condition, 'scene', self.cfg.parent.tokens)

    def encode(self, condition, *, cache_kv=False):
        if self.grasp.cfg.use_gap:
            condition = dict(condition, palm_gap=condition['h32'])
        if cache_kv and (self.training or torch.is_grad_enabled()):
            raise ValueError('K/V caching is inference-only; call eval() under no_grad')
        with torch.no_grad():
            context = self.grasp.encode(condition, cache_kv=cache_kv and self.scene_encoder is None)
        if self.scene_encoder is not None:
            points, mask = scene_inputs(condition, len(condition['object_points']))
            options = {'indices': condition['scene_fps_indices']} if 'scene_fps_indices' in condition else {}
            tokens, centers = self.scene_encoder(points, mask, **options)
            # Extend the existing cross-attention memory so frozen grasp weights load unchanged.
            context.tokens = (torch.cat((context.tokens[0], tokens), dim=1),)
            context.centers = (torch.cat((context.centers[0], centers), dim=1),)
            if cache_kv:
                context.kv = tuple(block.prepare_kv(context.tokens) for block in self.grasp.blocks)
        return context

    def training_loss(self, batch):
        from ...train.objectives import fm_pair
        pre, grasp, squeeze = batch['keypoints_gt'].unbind(1)
        context = self.encode(batch['condition'])
        hidden = self.grasp.features(grasp, grasp.new_ones(len(grasp)), context)
        losses = []
        if self.scene_encoder is not None:
            # Supervise how scene tokens condition the frozen grasp velocity field.
            state, time, target = fm_pair(grasp)
            prediction = self.grasp(state, time, context)
            losses.append((prediction.float() - target).square().mean())
        for flow, absolute in ((self.pregrasp, pre), (self.squeeze, squeeze)):
            state, time, target = fm_pair(absolute - grasp)
            features = flow.prepare(hidden, context.tokens[0], False)
            prediction = flow(state, time, grasp, features)
            losses.append((prediction.float() - target).square().mean())
        return sum(losses) / len(losses)
