"""Observation and scoring contract for the floating force ramp."""

import math
from dataclasses import dataclass
from typing import Literal, Mapping

import numpy as np


PROTOCOL_VERSION = "object-local-first-boundary/v1"
PHYSICS_DT_S = 0.004
SAMPLE_EVERY_STEPS = 5
SECONDS_TO_MG = 0.25
LIMIT_MG = 16.0
LAST_STEP = round(LIMIT_MG * SECONDS_TO_MG / PHYSICS_DT_S)
TRANSLATION_THRESHOLD_M = 0.020
ROTATION_THRESHOLD_RAD = math.radians(10)
SOFTMIN_TEMPERATURE = 2.0
GRAVITY_M_S2 = 9.8
AXIS_ORDER = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")


@dataclass(frozen=True)
class DirectionResult:
    status: Literal["CROSSED", "RIGHT_CENSORED", "UNKNOWN"]
    step: int
    load_mg: float | None
    trigger: Literal["TRANSLATION", "ROTATION", "BOTH"] | None = None
    error: str | None = None


def fixed_force_directions(initial_object_quaternion_wxyz):
    """Use fixed axes in scenes whose object axes align with the simulation."""
    quat = np.asarray(initial_object_quaternion_wxyz, dtype=float)
    if quat.shape != (4,) or not np.allclose(np.abs(quat), [1, 0, 0, 0], atol=1e-6, rtol=0.0):
        raise ValueError("Fixed force axes require an initially axis-aligned object")
    return np.asarray([
        [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1], [0, 0, -1],
    ], dtype=np.float32)


def observe_boundary(
    step: int,
    translation_m: float,
    rotation_rad: float,
    *,
    error: str | None = None,
) -> DirectionResult | None:
    """Return a terminal result, or None while the direction is active.

    The simulator feeds original observation steps in order, starting at zero,
    and stops observing a direction after it receives a terminal result.
    Numerical errors can terminate the direction at any physical step.
    """
    if not 0 <= step <= LAST_STEP:
        raise ValueError("Physical step outside the force ramp")
    if error is not None:
        return DirectionResult("UNKNOWN", step, None, error=error)
    if step % SAMPLE_EVERY_STEPS:
        raise ValueError("Pose observation outside the original sampling cadence")
    if not all(math.isfinite(x) and x >= 0 for x in (translation_m, rotation_rad)):
        return DirectionResult("UNKNOWN", step, None, error="invalid_pose_error")
    translation_hit = translation_m >= TRANSLATION_THRESHOLD_M
    rotation_hit = rotation_rad >= ROTATION_THRESHOLD_RAD
    if translation_hit or rotation_hit:
        if translation_hit and rotation_hit:
            trigger = "BOTH"
        else:
            trigger = "TRANSLATION" if translation_hit else "ROTATION"
        load_mg = step * PHYSICS_DT_S / SECONDS_TO_MG
        return DirectionResult("CROSSED", step, load_mg, trigger=trigger)
    if step == LAST_STEP:
        return DirectionResult("RIGHT_CENSORED", step, LIMIT_MG)
    return None


def softmin_score(directions: Mapping[str, DirectionResult]) -> float | None:
    """Combine six equal-weight loads, substituting the cap for censored loads."""
    if directions.keys() != set(AXIS_ORDER):
        raise ValueError("Expected exactly six local-axis results")
    loads = [directions[axis].load_mg for axis in AXIS_ORDER]
    if any(load is None for load in loads):
        return None
    minimum = min(loads)
    temperature = SOFTMIN_TEMPERATURE
    mean = math.fsum(math.exp((minimum - load) / temperature) for load in loads) / len(loads)
    return minimum - temperature * math.log(mean)
