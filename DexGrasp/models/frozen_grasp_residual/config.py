"""Frozen parent identity and independently recorded residual-branch dimensions."""
from dataclasses import dataclass, field
from functools import cached_property

from ..keypoint_flow.config import ModelConfig


@dataclass(frozen=True)
class FrozenResidualConfig:
    family: str = 'frozen_grasp_residual'
    grasp_model: dict = field(default_factory=dict)
    hand_reference_length_m: float = 0.0
    grasp_steps: int = 20
    parent_depth_label: str | None = None
    # Checkpoints written before branch dimensions were recorded used 2 x 256.
    residual_depth: int = 2
    residual_width: int = 256
    residual_heads: int = 4
    residual_self_attention_backend: str = 'auto'
    scene_conditioning: bool = False
    checkpoint_schema = 'dexgrasp-frozen-residual-v1'
    state_shape = (3, 21, 3)
    stages = 3

    @cached_property
    def parent(self):
        return ModelConfig(**self.grasp_model, hand_reference_length_m=self.hand_reference_length_m)

    @property
    def coord_scale_m(self):
        return self.parent.coord_scale_m

    @property
    def condition_keys(self):
        keys = tuple('h32' if key == 'palm_gap' else key for key in self.parent.condition_keys)
        return keys + ('scene_points', 'scene_mask') if self.scene_conditioning else keys

    def __post_init__(self):
        if type(self.scene_conditioning) is not bool:
            raise ValueError('scene_conditioning must be boolean')
        if self.parent.stages != 1 or self.parent.use_scene or self.parent.target != 'absolute':
            raise ValueError('frozen grasp requires a single-pose object-conditioned FM parent')
        if self.parent.use_gap and self.parent_depth_label != 'h32':
            raise ValueError('confirm parent_depth_label=h32 for a depth-enabled parent trained on this label')
        if type(self.grasp_steps) is not int or self.grasp_steps < 1:
            raise ValueError('grasp_steps must be positive')

    @staticmethod
    def validate_recipe(settings, dataset_format):
        if dataset_format != 'data_v2':
            raise ValueError('frozen residual training requires paired DataV2')
