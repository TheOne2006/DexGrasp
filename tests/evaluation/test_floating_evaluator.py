import unittest

import numpy as np
import torch
from torch import nn

from DexGrasp.evaluation.floating_evaluator import evaluator_loss, rank_candidates, score_candidates
from DexGrasp.models.keypoint_flow.config import ModelConfig
from DexGrasp.models.keypoint_flow.model import KeypointModel
from DexGrasp.models.production_evaluator import ProductionScoreEvaluator
from DexGrasp.models.shared.conditioning import EncodedCondition
from DexGrasp.models.six_axis_evaluator import DirectScoreEvaluator, score_from_loads


class PointEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.projection = nn.Linear(3, cfg.width)

    def forward(self, points, mask):
        centers = points[:, :4]
        return self.projection(centers), centers


def backbone():
    return KeypointModel(ModelConfig(
        width=16, depth=1, heads=2, tokens=4, stages=3,
        hand_reference_length_m=0.1, variant="object_only_h_less",
        geometry_source="grasp", target="residual",
    ), encoder_factory=PointEncoder)


class FloatingEvaluatorTest(unittest.TestCase):
    def test_production_keeps_grasp_embedding_and_frozen_encoder(self):
        parent = backbone()
        expected = parent.ids.weight + parent.stage_ids.weight[1]
        model = ProductionScoreEvaluator(parent)
        torch.testing.assert_close(parent.ids.weight, expected)
        self.assertIsNone(parent.stage_ids)
        self.assertFalse(parent.object_encoder.training)
        points = torch.randn(2, 21, 3, requires_grad=True)
        direction = torch.tensor([[0., 0., 1.], [0., 1., 0.]])
        predictions = model(dict(object_points=torch.randn(2, 1024, 3),
                                 grasp_direction_cmd=direction), points)
        evaluator_loss(predictions, torch.tensor([5., 12.])).backward()
        self.assertTrue(torch.isfinite(points.grad).all())
        self.assertGreater(points.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in parent.object_encoder.parameters()))

    def test_metric_scoring_and_encoder_precision(self):
        cloud = torch.randn(1024, 3)
        direction = torch.tensor([[0., 0., 2.], [0., 0., 0.], [0., 2., 0.]])
        valid = torch.tensor([True, False, True])
        for cls, shape in ((ProductionScoreEvaluator, (21, 3)), (DirectScoreEvaluator, (3, 21, 3))):
            model = cls(backbone()).eval()
            keypoints = torch.randn(3, *shape)
            keypoints[1] = torch.nan
            size = len(direction[valid])
            center = cloud.double().mean(0).float()
            scale = model.backbone.cfg.coord_scale_m
            cloud_norm = (cloud - center) / scale
            pts_norm = (keypoints[valid] - center) / scale
            for mode in ("fp32", "encoder-bf16"):
                with self.subTest(cls=cls.__name__, precision=mode):
                    with torch.no_grad(), torch.autocast("cpu", enabled=mode == "encoder-bf16"):
                        tokens, centers = model.backbone.object_encoder(cloud_norm[None], torch.ones(1, 1024))
                    ctx = EncodedCondition((tokens.float().expand(size, -1, -1),),
                                           (centers.float().expand(size, -1, -1),), None,
                                           torch.nn.functional.normalize(direction[valid], dim=-1))
                    with torch.no_grad(), torch.autocast("cpu", enabled=False):
                        expected = model(ctx, pts_norm)
                    scored = score_candidates(model, cloud, keypoints, direction, valid=valid,
                                              precision=mode, batch_size=1)
                    torch.testing.assert_close(scored[valid], expected)
                    self.assertTrue(torch.isnan(scored[1]))
                    self.assertTrue(((scored[valid] >= 0) & (scored[valid] <= 16)).all())
            with self.assertRaises(ValueError):
                score_candidates(model, cloud, keypoints, direction)
            empty = score_candidates(model, cloud, keypoints[:0], direction[:0])
            self.assertEqual(len(empty), 0)

    def test_ranking_is_stable_and_preserves_original_rows(self):
        scores = np.array([4., 3., 4., np.nan, 12., 12.])
        np.testing.assert_array_equal(rank_candidates(scores, top_k=3), [4, 5, 0])
        groups = np.array([8, 3, 8, 9, 3, 3])
        np.testing.assert_array_equal(rank_candidates(scores, direction_group=groups, top_k=2), [0, 2, 4, 5])
        np.testing.assert_array_equal(rank_candidates(np.array([np.nan])), [])

    def test_training_uses_scalar_targets_and_explicit_load_conversion(self):
        prediction = torch.tensor([6., 15.])
        target = torch.tensor([5., 16.])
        torch.testing.assert_close(evaluator_loss(prediction, target), torch.tensor(0.5))
        torch.testing.assert_close(score_from_loads(target[:, None].expand(-1, 6)), target)
        with self.assertRaises(ValueError):
            evaluator_loss(prediction, target[:, None].expand(-1, 6))
