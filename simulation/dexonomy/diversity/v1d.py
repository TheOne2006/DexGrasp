"""V1-D uses an object-frame palm-to-centroid unit direction and the V1-C remainder."""

import hashlib
from importlib.resources import files
import json
import math

import numpy as np

from .features import FeatureConfig, _array, _rotation
from .v1c import v1c_features_from_v1a
from .names import V1_D_NAME

PROFILE_RESOURCE = "resources/diversity_v1d.json"
PROFILE_RESOURCE_SHA256 = "551d81d79ba9eb35915800033c8adbd6c440c7699c94816cedfc961d716a02ff"
WEIGHT_NAMES = ("w_direction", "w_R", "w_h", "w_h32_m_inv2")
# Centre of the formal h32 4-by-8 palm sampling patch in the official palm frame.
PALM_CENTER_M = (0.026, 0.0, 0.050)
MIN_CENTER_DISTANCE_M = 1e-8


def load_v1d_profile():
    """Load the frozen condition/object-balanced Dexonomy 2000N calibration."""
    raw = files("dexonomy.diversity").joinpath(PROFILE_RESOURCE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROFILE_RESOURCE_SHA256:
        raise ValueError("Bundled V1-D configuration SHA256 mismatch")
    profile = json.loads(raw)
    if profile["name"] != V1_D_NAME or profile["schema"] != "dexonomy-frozen-diversity-v1d/v1":
        raise ValueError("Invalid V1-D calibration resource")
    if (profile["palm_center_local_m"] != list(PALM_CENTER_M)
            or profile["minimum_center_distance_m"] != MIN_CENTER_DISTANCE_M):
        raise ValueError("V1-D direction geometry differs from its frozen calibration")
    profile["configuration_resource"] = {
        "resource": PROFILE_RESOURCE, "sha256": PROFILE_RESOURCE_SHA256,
    }
    return profile


def profile_weights(profile):
    """Return direction, rotation, local hand and h32 coefficients."""
    return tuple(profile["weights"][name] for name in WEIGHT_NAMES)


def palm_to_object_directions(relative_root_m, relative_rotation):
    """Unit vectors from the h32 palm patch centre to the scaled mesh centroid.

    relative_root_m is the palm origin minus the scaled surface centroid in the
    object frame. relative_rotation maps the official palm frame to that frame.
    A palm centre within 1e-8 m of the centroid has undefined direction and is
    rejected with its row indices. No records are silently removed or imputed.
    """
    root = np.asarray(relative_root_m, dtype=np.float64)
    if root.ndim != 2 or root.shape[1] != 3:
        raise ValueError("relative_root_m must have shape (N,3)")
    root = _array(root, (len(root), 3), "relative_root_m")
    rotation = _rotation(relative_rotation, len(root), "relative_rotation")
    vector = -(root + rotation @ np.asarray(PALM_CENTER_M))
    distance = np.linalg.norm(vector, axis=1)
    bad = (~np.isfinite(distance)) | (distance <= MIN_CENTER_DISTANCE_M)
    if bad.any():
        indices = np.flatnonzero(bad)[:10].tolist()
        raise ValueError(f"Undefined V1-D palm-to-centroid direction at rows {indices}")
    return vector / distance[:, None]


def v1d_features_from_v1a(features, h32_m, object_radius_m, weights=None):
    """Convert standard hand50 (N,75) features to the weighted (N,76) V1-D layout.

    The first three columns become a weighted unit direction. Rotation, palm-local
    Sharpa21 and h32 retain their V1-C definitions. The per-row original RMS mesh
    radius only restores archived physical root coordinates before unitization.
    """
    z = np.asarray(features, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 75 or not np.isfinite(z).all():
        raise ValueError("V1-D requires finite (N,75) default V1-A features")
    radius = _array(object_radius_m, (len(z),), "object_radius_m")
    if np.any(radius <= 0):
        raise ValueError("object_radius_m must be positive")
    if weights is None:
        weights = profile_weights(load_v1d_profile())
    result = v1c_features_from_v1a(z, h32_m, weights)
    base = FeatureConfig()
    root = z[:, :3] * ((base.eta_t / math.sqrt(base.w_t)) * radius[:, None])
    rotation = z[:, 3:12].reshape(-1, 3, 3) * (math.sqrt(2) * base.theta0 / math.sqrt(base.w_R))
    result[:, :3] = math.sqrt(weights[0]) * palm_to_object_directions(root, rotation)
    return result
