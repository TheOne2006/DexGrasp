"""Approach imitation and state-feedback policies for the floating Sharpa task."""
import numpy as np
import torch
from torch import nn

from .grip_env import FINGERS, TICKS, condition, progress_at


CONDITION_DIM = 3*29 + 2
OBS_DIM = CONDITION_DIM + 36 + 34 + 22 + 6


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.Tanh(), nn.Linear(128, 128),
                         nn.Tanh(), nn.Linear(128, outputs))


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


class ApproachBC(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = network(CONDITION_DIM, 6)

    def forward(self, ref):
        # Only the approach segment has intermediate demonstration targets.
        return self.net(ref).tanh() * (1 - ref[:, -2:-1])


class GripPolicy(nn.Module):
    def __init__(self, baseline=None):
        super().__init__()
        self.baseline = baseline
        if baseline is not None:
            baseline.requires_grad_(False)
        self.actor = network(OBS_DIM, 6)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.critic = network(OBS_DIM, 1)
        self.log_std = nn.Parameter(torch.full((6,), -0.7))

    def forward(self, obs):
        return self.actor(obs), self.log_std.clamp(-4., 1.).exp(), self.critic(obs).squeeze(-1)

    def action(self, obs, latent):
        action = latent.tanh()
        if self.baseline is not None:
            action = (self.baseline(obs[:, :CONDITION_DIM]) + 0.25*action).clamp(-1, 1)
        return action


def bc_loss(model, ref, target, mask):
    prediction = progress_at(ref[:, -1:], model(ref))
    return ((prediction-target).square()*mask).sum() / mask.sum().clamp_min(1)
