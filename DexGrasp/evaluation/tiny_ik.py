"""IK admission for native Floating and Tabletop Tiny replay, in simulator joint order."""
import numpy as np
from scipy.spatial.transform import Rotation

from DexGrasp.geometry.inverse_kinematics import decode_keypoints
from DexGrasp.data.generation.floating.init.stage_admission import FINITE_CONTROLS


def solve_frame(points, hand, direction, order, object_pose, world, alignment, *, bounded):
    q = np.full(29, np.nan, np.float32)
    diag = np.full(4, np.nan)
    try:
        pose = decode_keypoints(points, hand, direction.copy(), enforce_joint_limits=bounded)
        diag[:] = [pose['optimizer_success'], pose['joint_limits_valid'],
                   pose['reconstruction_error_m'], pose['palm_registration_error_m']]
        wrist = Rotation.from_matrix(world @ pose['R'] @ alignment.T).as_quat(scalar_first=True)
        q[:] = np.r_[world @ pose['t'] + object_pose[:3], wrist, pose['q'][order]]
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        pass
    return q, diag


def solve_finite_candidate(job, hand):
    keypoints, direction, order, object_pose = job
    world = Rotation.from_quat(object_pose[3:], scalar_first=True).as_matrix()
    alignment = np.asarray(hand.spec['official_from_grasp_rotation'])
    # Test the actual float32 representation written to Tiny inputs.npz.
    endpoints = np.full((3, 29), np.nan, dtype=np.float32)
    diagnostics = np.full((3, 4), np.nan)
    if np.shape(keypoints) != (3, 21, 3):
        return endpoints, diagnostics, False
    for frame, points in enumerate(keypoints):
        endpoints[frame], diagnostics[frame] = solve_frame(points, hand, direction, order, object_pose,
                                                          world, alignment, bounded=frame != 2)
    return endpoints, diagnostics, bool(np.isfinite(endpoints).all())
