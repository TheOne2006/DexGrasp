"""Ordered grasp stages and transforms between normalized, object and world coordinates."""
import numpy as np

STAGE_ORDER = ('pregrasp', 'grasp', 'squeeze')


def world_keypoints(generated, center, scale, candidates):
    poses = generated.unflatten(0, (len(center), candidates))
    origin = center.view(len(center), *([1] * (poses.ndim - 2)), 3)
    return poses * scale + origin


def world_hand_pose(pose, *, world_from_input_R, world_from_input_t, official_from_decoded_R):
    """Undo hand-frame calibration and object-local coordinates exactly once.

    Input translations are already metric and object scale is already baked in.
    Controls supplied to export_request are separately defined in world/official
    hand coordinates, and are not transformed by this helper.
    """
    rotations = [np.asarray(x, float) for x in
                 (pose['R'], world_from_input_R, official_from_decoded_R)]
    for R in rotations:
        if (R.shape != (3, 3) or not np.isfinite(R).all()
                or not np.allclose(R.T@R, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(R), 1, atol=1e-5)):
            raise ValueError('frame transforms must be proper rotations')
    R, W, A = rotations
    t, origin = np.asarray(pose['t'], float), np.asarray(world_from_input_t, float)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (t, origin)):
        raise ValueError('finite metric translations required')
    return dict(R=(W@R@A.T).tolist(), t=(W@t+origin).tolist(), q=pose['q'])
