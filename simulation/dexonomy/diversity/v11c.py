"""Diversity V1.1-C uses physical palm translation relative to the scaled mesh centroid."""

import hashlib
from importlib.resources import files
import json

import numpy as np

from .features import FeatureConfig
from .names import canonical_metric_name
from .v1c import v1c_features_from_v1a

V1_1_C_NAME = "diversity-V1.1-C"
PROFILE_RESOURCE = "resources/diversity_v11c.json"
PROFILE_RESOURCE_SHA256 = "2f3f1c3274caed153c9c7a4392b9324e46701bd15062bc0be10aa819a2573a13"
WEIGHT_NAMES = ("w_t_m_inv2", "w_R", "w_h", "w_h32_m_inv2")


def load_v11c_profile():
    """Read and verify the frozen 2000N Dexonomy reference calibration."""
    raw = files("dexonomy.diversity").joinpath(PROFILE_RESOURCE).read_bytes()
    signature = hashlib.sha256(raw).hexdigest()
    if signature != PROFILE_RESOURCE_SHA256:
        raise ValueError("Bundled V1.1-C configuration SHA256 mismatch")
    profile = json.loads(raw)
    if profile["name"] != V1_1_C_NAME or profile["schema"] != "dexonomy-frozen-diversity-v1.1c/v1":
        raise ValueError("Invalid V1.1-C calibration resource")
    profile["configuration_resource"] = {"resource": PROFILE_RESOURCE, "sha256": signature}
    return profile


def profile_weights(profile):
    """Coefficients for position in m, rotation, hand landmarks, and h32 in m."""
    return tuple(profile["weights"][name] for name in WEIGHT_NAMES)


def v11c_features_from_v1a(features, h32_m, object_radius_m, weights=None):
    """Convert default hand50 N×75 features to weighted V1.1-C N×76 descriptors.

    object_radius_m is the original scaled mesh RMS surface radius for each row.
    It reverses the archived V1-A palm normalization, restoring object-local
    centroid-relative metres before comparing any pair, including across scales.
    """
    z = np.asarray(features, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 75:
        raise ValueError("V1.1-C requires (N,75) default V1-A features")
    radius = np.asarray(object_radius_m, dtype=np.float64)
    if radius.shape != (len(z),) or not np.isfinite(radius).all() or np.any(radius <= 0):
        raise ValueError("object_radius_m must contain one finite positive RMS radius per feature row")
    if weights is None:
        weights = profile_weights(load_v11c_profile())
    weighted = v1c_features_from_v1a(z, h32_m, weights)
    weighted[:, :3] *= (FeatureConfig().eta_t * radius)[:, None]
    if not np.isfinite(weighted[:, :3]).all():
        raise ValueError("V1.1-C palm descriptor overflow")
    return weighted
