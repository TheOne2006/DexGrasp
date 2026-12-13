"""Single-grasp Tabletop production evaluator on a strictly loaded T2 backbone."""
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F
from DexGrasp.models.checkpoint import load_model
from DexGrasp.models.shared.conditioning import EncodedCondition


class TabletopEvaluator(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        cfg = backbone.cfg
        if not (backbone.method == "fm" and cfg.stages == 3 and cfg.keypoints == 21
                and cfg.optional_grasp_conditions and cfg.use_scene and cfg.shared_scene_backbone
                and cfg.alternate_scene_attention and cfg.geometry_source == "grasp"
                and cfg.target == "absolute" and cfg.coord_scale_m == .2):
            raise ValueError("Expected the T2 three-frame Tabletop generator")
        self.backbone = backbone
        backbone.object_encoder.requires_grad_(False)
        # Mode 1 always masks the gap embedding. Keep it frozen, even in online mode.
        backbone.gap.requires_grad_(False)
        with torch.no_grad():
            backbone.ids.weight.add_(backbone.stage_ids.weight[1])
        backbone.stage_ids = None
        backbone.cfg = replace(cfg, stages=1)
        backbone.head = nn.Identity()
        for block in backbone.blocks:
            block.bias_repeats = 1
        self.queries = nn.Parameter(torch.empty(6, cfg.width))
        nn.init.normal_(self.queries, std=cfg.width ** -.5)
        self.pool = nn.MultiheadAttention(cfg.width, cfg.heads, batch_first=True)
        def head():
            return nn.Sequential(nn.LayerNorm(cfg.width), nn.Linear(cfg.width, cfg.width),
                                 nn.SiLU(), nn.Linear(cfg.width, 1))
        self.success = head()
        self.quality = head()
        self.train()

    @classmethod
    def from_checkpoint(cls, path):
        model, state = load_model(path, "cpu")
        if state["step"] != 10000:
            raise ValueError("Wrong T2 parent")
        return cls(model)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.object_encoder.eval()
        return self

    @torch.no_grad()
    def encode(self, obj, scene, mask):
        enc = self.backbone.object_encoder
        return enc(obj, torch.ones_like(obj[..., 0]), scene_points=scene, scene_mask=mask)

    def condition(self, tokens, centers, wrist):
        if tokens.size(1) != 2 * self.backbone.cfg.tokens:
            raise ValueError("Need both object and scene features")
        return EncodedCondition(tokens.chunk(2, 1), centers.chunk(2, 1), None,
                                F.normalize(wrist.float(), dim=-1),
                                direction_visible=torch.ones_like(wrist[:, 0], dtype=torch.bool))

    def forward(self, condition, grasp):
        if grasp.shape[1:] != (21, 3):
            raise ValueError("Expected one grasp in T2 coordinates")
        t = grasp.new_ones(len(grasp), dtype=torch.float32)
        tokens = self.backbone.features(grasp, t, condition)
        q = self.queries[None].expand(len(grasp), -1, -1)
        features = (q + self.pool(q, tokens, tokens, need_weights=False)[0]).mean(1)
        logit = self.success(features).squeeze(-1).float()
        score = 16 * self.quality(features).squeeze(-1).float().sigmoid()
        return logit, score


def objectives(logit, score, success, measured_s):
    valid = success >= 0
    known = valid & (success == 1) & torch.isfinite(measured_s)
    bce = F.binary_cross_entropy_with_logits(logit[valid], success[valid].float(), reduction="sum")
    reg = F.smooth_l1_loss(score[known], measured_s[known].float(), beta=1., reduction="sum")
    return torch.stack((bce, reg))


def distributed_loss(sums, global_counts, world_size):
    """DDP averages gradients. Each microbatch uses the same full-step denominators."""
    weights = sums.new_tensor([1., .05]) * world_size / global_counts.clamp_min(1)
    return (sums * weights).sum()
