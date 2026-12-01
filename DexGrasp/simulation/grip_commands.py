"""Sharpa control-time and finger-channel conventions shared with the grip policies."""
import torch


FINGERS = ("thumb", "index", "middle", "ring", "pinky")


TICKS = 10  # policy ticks per segment; each tick advances ten 4 ms physics steps


def condition(poses, phase, tick):
    """Three ordered endpoints, segment id, and next normalized control time."""
    clock = poses.new_tensor([phase, tick / TICKS]).expand(len(poses), 2)
    return torch.cat((poses.flatten(1), clock), dim=1)


def progress_at(t, action):
    """Zero is linear; a bounded perturbation vanishes at both endpoints."""
    return t + t * (1 - t) * action.clamp(-1, 1)
