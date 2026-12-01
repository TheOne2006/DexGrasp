"""GPU grip environment and its control-time conventions."""
__all__ = ["GripEnv"]


def __getattr__(name):
    if name == "GripEnv":
        from .environment import GripEnv
        return GripEnv
    raise AttributeError(name)
