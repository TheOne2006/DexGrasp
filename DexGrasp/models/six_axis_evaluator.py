"""Predict capped Floating ramp loads from executed, FK-reconstructed poses."""
import math

import torch
from torch import nn

from ..envs.dexonomy.stages.floating_force_ramp import AXIS_ORDER, LIMIT_MG, SOFTMIN_TEMPERATURE
from .checkpoint import load_model
from .keypoint_flow.model import KeypointModel
from .shared.conditioning import EncodedCondition


class SixAxisEvaluator(nn.Module):
    """Takes ownership of a loaded three-stage FM backbone, including its point encoder."""

    def __init__(self, backbone):
        super().__init__()
        if (not isinstance(backbone, KeypointModel) or backbone.method != 'fm'
                or backbone.cfg.stages != 3 or backbone.cfg.keypoints != 21
                or backbone.cfg.use_scene or backbone.cfg.use_gap):
            raise ValueError('expected an object-only three-stage no-h keypoint FM backbone')
        self.backbone = backbone
        backbone.head = nn.Identity()
        backbone.object_encoder.requires_grad_(False)
        width = backbone.cfg.width
        self.queries = nn.Parameter(torch.empty(len(AXIS_ORDER), width))
        nn.init.normal_(self.queries, std=width ** -0.5)
        self.pool = nn.MultiheadAttention(width, backbone.cfg.heads, batch_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                     nn.SiLU(), nn.Linear(width, 1))
        self.train()

    @classmethod
    def from_fm_checkpoint(cls, path, device='cpu', *, encoder_factory=None):
        # Load on CPU first so the new readout and pretrained layers move together.
        backbone, _ = load_model(path, 'cpu', encoder_factory=encoder_factory)
        return cls(backbone).to(device)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.object_encoder.eval()  # Frozen sparse BatchNorm statistics.
        return self

    def query_features(self, condition, keypoints_gt):
        """Both cloud and absolute FK points use the checkpoint's centered, scaled frame."""
        state = self.backbone.cfg.training_state(keypoints_gt)
        endpoint = torch.ones(len(state), device=state.device, dtype=torch.float32)
        if not isinstance(condition, EncodedCondition):
            condition = self.backbone.encode(condition)
        tokens = self.backbone.features(state, endpoint, condition)
        queries = self.queries.unsqueeze(0).expand(len(state), -1, -1)
        pooled, _ = self.pool(queries, tokens, tokens, need_weights=False)
        return queries + pooled

    def forward(self, condition, keypoints_gt):
        logits = self.readout(self.query_features(condition, keypoints_gt)).squeeze(-1).float()
        return LIMIT_MG * torch.sigmoid(logits)


class DirectScoreEvaluator(SixAxisEvaluator):
    """Use the same six attention queries and one readout to regress the protocol score."""

    def forward(self, condition, keypoints_gt):
        pooled = self.query_features(condition, keypoints_gt).mean(dim=1)
        logits = self.readout(pooled).squeeze(-1).float()
        return LIMIT_MG * torch.sigmoid(logits)


def score_from_loads(loads):
    """Differentiable T=2 log-mean-exp in the simulator's object-local axis order."""
    if loads.shape[-1] != len(AXIS_ORDER):
        raise ValueError('expected six directional loads')
    values = loads.float() if loads.dtype in (torch.float16, torch.bfloat16) else loads
    return -SOFTMIN_TEMPERATURE * (torch.logsumexp(-values / SOFTMIN_TEMPERATURE, dim=-1)
                                   - math.log(len(AXIS_ORDER)))
