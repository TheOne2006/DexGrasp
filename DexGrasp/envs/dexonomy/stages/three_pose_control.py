"""Three-endpoint controller shared by generation and prediction replay."""
import numpy as np

from DexGrasp.envs.dexonomy.stages.eval_force_closure_warp import _interpolate_segment


def three_pose_controls(endpoints):
    poses = np.asarray(endpoints, dtype=np.float64)
    if poses.shape != (3, 29) or not np.isfinite(poses).all():
        raise ValueError("Expected three finite native Sharpa poses of width 29")
    if not np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1., atol=1e-5):
        raise ValueError("Expected unit wrist quaternions (wxyz)")
    pregrasp, grasp, squeeze = poses
    return np.concatenate([
        _interpolate_segment(pregrasp, grasp, "ee_pose", 20),
        _interpolate_segment(grasp, squeeze, "ee_pose", 5),
    ])
