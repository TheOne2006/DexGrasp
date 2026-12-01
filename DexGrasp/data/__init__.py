"""Training datasets, split audits and grasp data generation."""
from importlib import import_module

__all__ = ["GraspDataset", "ThreeStageDataset", "PackedTrainingDataset", "audit_dataset"]

_MODULES = {
    "GraspDataset": ".hdf5",
    "ThreeStageDataset": ".hdf5",
    "PackedTrainingDataset": ".packed",
    "audit_dataset": ".audit",
}


def __getattr__(name):
    """Keep data preparation and generation CLI imports independent of training dependencies."""
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module(_MODULES[name], __name__), name)
    globals()[name] = value
    return value
