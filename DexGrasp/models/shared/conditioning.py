"""Per-block condition selection and normalized Transformer inputs."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class BlockConditions:
    """Independent condition inputs to one Transformer block. Time is always present."""
    adaln: bool = True
    direction_adaln: bool = False
    geometry_bias: bool = False
    depth: bool = False

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) is not bool:
                raise ValueError(f'conditioning.{name} must be boolean')
        if self.direction_adaln and not self.adaln:
            raise ValueError('direction_adaln requires AdaLN in the same block')

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict) or value.keys() - cls.__dataclass_fields__.keys():
            raise ValueError('unknown conditioning field or invalid block configuration')
        return cls(**value)


@dataclass
class EncodedCondition:
    tokens: tuple
    centers: tuple
    gap_embedding: torch.Tensor | None
    direction: torch.Tensor | None
    kv: tuple | None = None
    direction_embedding: torch.Tensor | None = None
    direction_visible: torch.Tensor | None = None
    scene_visible: torch.Tensor | None = None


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


def scene_inputs(condition, batch_size, *, environment_only=False):
    if environment_only:
        scene = condition['scene_points']
        if 'scene_mask' in condition or scene.shape != (batch_size, 1024, 3) or not torch.isfinite(scene).all():
            raise ValueError('expected 1024 finite environment points without a scene_mask')
        return scene, torch.zeros_like(scene[..., 0])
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
