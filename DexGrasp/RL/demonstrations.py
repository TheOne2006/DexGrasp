"""Project tracked approach knots into supervised targets and compute masked loss."""
import numpy as np
import torch
from DexGrasp.simulation.grip_commands import FINGERS, TICKS, condition, progress_at


def demonstrations(pack, joint_order):
    """Project the observed knots onto the wrist translation and five joint paths."""
    groups = [np.arange(3)] + [
        np.array([7+j for j, name in enumerate(joint_order) if name.split("_")[1] == finger])
        for finger in FINGERS
    ]
    targets, masks = [], []
    for i, poses in enumerate(pack["demos"]):
        lo, hi = pack["offsets"][i:i+2]
        path = np.vstack((pack["knots"][lo:hi], poses[1]))
        # Stored knots are ordered but have no original wall-clock timestamps.
        source_t = np.linspace(0., 1., len(path))
        fractions = np.arange(1, TICKS) / TICKS
        channels, mask = [], []
        for indices in groups:
            start, end = poses[:2, indices]
            delta = end - start
            norm2 = delta @ delta
            curve = (path[:, indices]-start) @ delta / max(norm2, 1e-12)
            curve = np.maximum.accumulate(curve.clip(0, 1))
            channels.append(np.interp(fractions, source_t, curve))
            mask.append(norm2 > 1e-10 and hi-lo > 1)
        targets.append(np.stack(channels, axis=-1))
        masks.append(mask)
    poses = torch.from_numpy(pack["demos"]).float()
    ref = torch.stack([condition(poses, 0, tick) for tick in range(1, TICKS)], dim=1)
    target = torch.tensor(np.asarray(targets), dtype=torch.float32)
    mask = torch.tensor(masks)[:, None, :].expand_as(target)
    return ref.flatten(0, 1), target.flatten(0, 1), mask.flatten(0, 1)


def bc_loss(model, ref, target, mask):
    prediction = progress_at(ref[:, -1:], model(ref))
    return ((prediction-target).square()*mask).sum() / mask.sum().clamp_min(1)
