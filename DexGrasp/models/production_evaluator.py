"""Single IK grasp to post-refinement score, initialized from three-stage F5."""
from dataclasses import replace

import torch

from .six_axis_evaluator import DirectScoreEvaluator


class ProductionScoreEvaluator(DirectScoreEvaluator):
    """Use object points and one grasp (21 FK points and its official wrist +Z)."""

    def __init__(self, backbone):
        super().__init__(backbone)
        # Preserve the grasp token embedding without expanding the pose to 3 frames.
        with torch.no_grad():
            backbone.ids.weight.add_(backbone.stage_ids.weight[1])
        backbone.stage_ids = None
        backbone.cfg = replace(backbone.cfg, stages=1, target='absolute')
        for block in backbone.blocks:
            block.bias_repeats = 1

    def forward(self, condition, grasp):
        if grasp.ndim != 3 or grasp.shape[1:] != (21, 3):
            raise ValueError('Expected one IK grasp [B, 21, 3]')
        return super().forward(condition, grasp)
