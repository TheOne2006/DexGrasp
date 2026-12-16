"""Rank pre-refinement Floating candidates with the production or direct evaluator."""
import argparse
from pathlib import Path

import numpy as np
import torch

from DexGrasp.models.production_evaluator import ProductionScoreEvaluator
from DexGrasp.models.shared.conditioning import EncodedCondition
from DexGrasp.models.six_axis_evaluator import DirectScoreEvaluator


_MODELS = {
    "production": (ProductionScoreEvaluator, "production_s_v1"),
    "direct": (DirectScoreEvaluator, "direct_s"),
}


def load_evaluator(kind, backbone_checkpoint, checkpoint, *, device="cpu", precision="fp32"):
    """Restore an evaluator using its F5 architecture checkpoint and full trained state."""
    model_type, target = _MODELS[kind]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("target") != target:
        raise ValueError(f"Expected an evaluator checkpoint with target {target!r}")
    model = model_type.from_fm_checkpoint(backbone_checkpoint, device=device)
    model.load_state_dict(state["model"], strict=True)
    if kind == "direct" and torch.device(device).type == "cuda" and precision == "encoder-bf16":
        encoder = model.backbone.object_encoder
        encoder.fps_backend = "triton"
        encoder.select_tokens_before_slice = True
    return model.requires_grad_(False).eval()


@torch.inference_mode()
def score_candidates(model, object_points, keypoints, directions, *, valid=None,
                     precision="fp32", batch_size=None):
    """Score one scene in object-local metres, returning float32 S in candidate order.

    Production uses grasp FK and the actual wrist +Z in object axes. Direct uses
    three-frame FK and the command direction. Invalid rows remain NaN.
    """
    if model.training:
        raise ValueError("Call model.eval() before scoring")
    if precision not in ("fp32", "encoder-bf16"):
        raise ValueError("Expected fp32 or encoder-bf16 precision")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("Expected a positive batch size")
    device = next(model.parameters()).device
    cloud, points, direction = (
        torch.as_tensor(x, dtype=torch.float32, device=device)
        for x in (object_points, keypoints, directions)
    )
    pose_shape = (21, 3) if isinstance(model, ProductionScoreEvaluator) else (3, 21, 3)
    if cloud.shape != (1024, 3) or not torch.isfinite(cloud).all():
        raise ValueError("Expected 1024 finite object points")
    if points.ndim != len(pose_shape) + 1 or points.shape[1:] != pose_shape:
        raise ValueError(f"Expected keypoints with shape [N, {pose_shape}]")
    if direction.shape != (len(points), 3):
        raise ValueError("Expected one direction per candidate")
    mask = (torch.ones(len(points), dtype=torch.bool, device=device) if valid is None
            else torch.as_tensor(valid, device=device))
    if mask.shape != (len(points),) or mask.dtype != torch.bool:
        raise ValueError("Expected a boolean mask of shape [N]")
    indices = torch.where(mask)[0]
    scores = torch.full((len(points),), torch.nan, dtype=torch.float32, device=device)
    if not len(indices):
        return scores
    points, direction = points[indices], direction[indices]
    if (not torch.isfinite(points).all() or not torch.isfinite(direction).all()
            or (torch.linalg.vector_norm(direction, dim=-1) <= 1e-8).any()):
        raise ValueError("Valid rows require finite keypoints and finite nonzero directions")
    direction = torch.nn.functional.normalize(direction, dim=-1)
    center = cloud.double().mean(0).float()
    scale = model.backbone.cfg.coord_scale_m
    cloud = ((cloud - center) / scale)[None]
    points = (points - center) / scale
    chunk_size = batch_size or len(indices)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "encoder-bf16"):
        tokens, centers = model.backbone.object_encoder(cloud, cloud.new_ones((1, 1024)))
    tokens, centers = tokens.float(), centers.float()
    with torch.autocast(device.type, enabled=False):
        for start in range(0, len(indices), chunk_size):
            sl = slice(start, start + chunk_size)
            count = len(direction[sl])
            condition = EncodedCondition(
                (tokens.expand(count, -1, -1),), (centers.expand(count, -1, -1),), None,
                direction[sl],
            )
            scores[indices[sl]] = model(condition, points[sl]).float()
    if not torch.isfinite(scores[indices]).all():
        raise FloatingPointError("Nonfinite evaluator prediction for an eligible candidate")
    return scores


def rank_candidates(scores, *, direction_group=None, top_k=None):
    """Return original rows by descending S within each group, with input order for ties."""
    values = np.asarray(scores)
    if values.ndim != 1 or values.dtype.kind != "f" or np.isinf(values).any():
        raise ValueError("Expected one floating-point score per row, with NaN for unscored rows")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("Expected a positive per-group top k")
    groups = np.zeros(len(values), dtype=np.int64) if direction_group is None else np.asarray(direction_group)
    if groups.shape != values.shape or groups.dtype.kind not in "iu":
        raise ValueError("Expected integer group IDs of shape [N]")
    _, first = np.unique(groups, return_index=True)
    rows = []
    for group in groups[np.sort(first)]:
        indices = np.flatnonzero((groups == group) & np.isfinite(values))
        order = np.argsort(-values[indices], kind="stable")
        rows.extend(indices[order[:top_k]])
    return np.asarray(rows, dtype=np.int64)


def evaluator_loss(predictions, physical_scores):
    """Smooth L1 for scalar physical S labels, shared by both training recipes."""
    if (predictions.ndim != 1 or physical_scores.shape != predictions.shape
            or not torch.isfinite(physical_scores).all()):
        raise ValueError("Expected one finite physical score per prediction")
    return torch.nn.functional.smooth_l1_loss(predictions.float(), physical_scores.float(), beta=1.0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=_MODELS, required=True)
    parser.add_argument("--backbone", type=Path, required=True, help="trusted F5 FM checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="single-object input NPZ")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp32", "encoder-bf16"), default="fp32")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--top-k", type=int, help="maximum selected rows per direction group")
    args = parser.parse_args(argv)
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    model = load_evaluator(args.kind, args.backbone, args.checkpoint,
                           device=args.device, precision=args.precision)
    with np.load(args.input, allow_pickle=False) as inputs:
        pose = "grasp_keypoints" if args.kind == "production" else "keypoints"
        direction = "wrist_direction" if args.kind == "production" else "command_direction"
        scores = score_candidates(
            model, inputs["object_points"], inputs[pose], inputs[direction],
            valid=inputs.get("valid"), precision=args.precision, batch_size=args.batch_size,
        ).cpu().numpy()
        rows = rank_candidates(scores, direction_group=inputs.get("direction_group"), top_k=args.top_k)
    with args.output.open("xb") as output:
        np.savez(output, scores=scores, selected_rows=rows)


if __name__ == "__main__":
    main()
