"""Observation dimensions and shared actor/critic MLP architecture."""
from torch import nn


CONDITION_DIM = 3*29 + 2


OBS_DIM = CONDITION_DIM + 36 + 34 + 22 + 6


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.Tanh(), nn.Linear(128, 128),
                         nn.Tanh(), nn.Linear(128, outputs))
