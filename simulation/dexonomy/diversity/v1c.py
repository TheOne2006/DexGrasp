"""diversity-V1C: the three V1-A blocks plus the formal grasp-frame h32 in metres."""

import hashlib
from importlib.resources import files
import json

import numpy as np

from .features import FeatureConfig

V1_C_NAME = "diversity-V1C"
WEIGHT_NAMES = ("w_t", "w_R", "w_h", "w_h32_m_inv2")
PROFILE_RESOURCE = "resources/diversity_v1c.json"
PROFILE_RESOURCE_SHA256 = "ef7262d123a5ee64c07bd27886bc94293cfae05d17f8b92f1c50f2c012498a0c"


def load_v1c_profile():
    """Load frozen coefficients and reference-population provenance."""
    raw = files("dexonomy.diversity").joinpath(PROFILE_RESOURCE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROFILE_RESOURCE_SHA256:
        raise ValueError("Bundled V1C configuration SHA256 mismatch")
    profile = json.loads(raw)
    if profile["name"] != V1_C_NAME or profile["schema"] != "dexonomy-frozen-diversity-v1c/v1":
        raise ValueError("Invalid V1C calibration resource")
    profile["configuration_resource"] = {
        "resource": PROFILE_RESOURCE, "sha256": PROFILE_RESOURCE_SHA256,
    }
    return profile


def profile_weights(profile):
    """Return the four coefficients in translation, rotation, hand, h32 order."""
    return tuple(profile["weights"][name] for name in WEIGHT_NAMES)


def v1c_features_from_v1a(features, h32_m, weights=None):
    """Reweight standard hand50 N×75 features and append one h32 coordinate.

    Input features must use the default V1-A (hand50) weights, K21, and length
    scales. Raw h32 is the grasp-frame mean of the 32 unsigned palm sample
    distances to the scaled target triangle mesh, in metres. The fourth
    coefficient acts directly on (h32_i - h32_j)² and has units 1/m².
    """
    z = np.asarray(features, dtype=np.float64)
    h32 = np.asarray(h32_m, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 75 or not np.isfinite(z).all():
        raise ValueError("V1C requires finite (N,75) default V1-A features")
    if h32.shape != (len(z),) or not np.isfinite(h32).all() or np.any(h32 < 0):
        raise ValueError("h32 must be a finite nonnegative (N,) array in metres")
    if weights is None:
        weights = profile_weights(load_v1c_profile())
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (4,) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("V1C requires four finite positive distance coefficients")
    base = FeatureConfig()
    scales = np.sqrt(weights / [base.w_t, base.w_R, base.w_h, 1.])
    result = np.empty((len(z), 76), dtype=np.float64)
    result[:, :3] = z[:, :3] * scales[0]
    result[:, 3:12] = z[:, 3:12] * scales[1]
    result[:, 12:75] = z[:, 12:] * scales[2]
    result[:, 75] = h32 * scales[3]
    if not np.isfinite(result).all():
        raise ValueError("V1C descriptor overflow")
    return result
