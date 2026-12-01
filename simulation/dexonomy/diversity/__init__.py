"""Global pair diversity of native DexGrasp outputs: Sharpa21 and frozen hand50.

``evaluate_dataset`` reads trusted native output dictionaries and defaults to
V1-D with exact all-record pairs. Use metric="A" for V1-A. ``evaluate_pair_features`` accepts already weighted
descriptors. Neither fits a kernel to the evaluated input or groups its pairs.
"""
from ._version import __version__
from .features import FeatureConfig
from .names import DEFAULT_METRIC, V1_A_NAME
from .v1c import V1_C_NAME, load_v1c_profile, v1c_features_from_v1a
from .v11c import V1_1_C_NAME, load_v11c_profile, v11c_features_from_v1a
from .v1d import V1_D_NAME, load_v1d_profile, v1d_features_from_v1a
from .hand import SharpaHand
from .metrics import evaluate_pair_features
from .evaluator import evaluate_dataset

__all__ = [
    "evaluate_dataset", "evaluate_pair_features", "FeatureConfig", "SharpaHand",
    "DEFAULT_METRIC", "V1_A_NAME",
    "V1_C_NAME", "load_v1c_profile", "v1c_features_from_v1a",
    "V1_1_C_NAME", "load_v11c_profile", "v11c_features_from_v1a",
    "V1_D_NAME", "load_v1d_profile", "v1d_features_from_v1a", "__version__",
]
