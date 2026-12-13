"""Turn a verified Tabletop pose packet into data_v2 labels, without changing controls.

The caller authenticates COMMIT and file hashes, checks split/mesh exclusions and
claim ownership, then supplies rows and inputs in packet order. One call per pose.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from DexGrasp.data.formal_corpus import batched_fk


def lifted_indices(rows, inputs):
    """Select only confirmed lifts. A missing ramp score is still a valid lift."""
    ids = inputs["id"].tolist()
    if ids != [r["id"] for r in rows] or len(set(ids)) != len(ids):
        raise ValueError("Duplicate or misaligned candidate IDs")
    controls = inputs["refined_controls"]
    if controls.shape != (len(rows), 3, 29):
        raise ValueError("Expected three native Sharpa targets per candidate")
    indices = []
    for index, row in enumerate(rows):
        if (row.get("lift") or {}).get("status") != "LIFTED":
            continue
        if (row.get("refine") or {}).get("status") != "PASS":
            raise ValueError(f"Lift without executed refine for {ids[index]}")
        if not np.isfinite(controls[index]).all():
            raise ValueError(f"Incomplete refined controls for {ids[index]}")
        indices.append(index)
    return np.asarray(indices, dtype=np.int64)


def object_labels(hand, scene, controls, measure_depth):
    """Map selected world controls to scaled object coordinates.

    measure_depth receives batched official grasp rotations and translations
    and returns one mean distance in metres per grasp, using the 32 palm probes.
    Native q order must already match the hand spec. Preserve squeeze overdrive.
    """
    if scene["stage_order"] != ["pregrasp", "grasp", "squeeze"]:
        raise ValueError("Unexpected control stage order")
    if scene["control_frame"] != "world_xyz_wxyz_radians":
        raise ValueError("Expected world controls with scalar-first quaternions")
    if (scene["native_to_spec_indices"] != list(range(22))
            or scene["hand_spec_joint_order"] != hand.spec["joint_order"]):
        raise ValueError("Unexpected native joint order")
    pose = np.asarray(scene["world_from_object_pose"], dtype=np.float64)
    u = np.asarray(controls, dtype=np.float64)
    if pose.shape != (7,) or u.ndim != 3 or u.shape[1:] != (3, 29) or not len(u):
        raise ValueError("Expected a pose and a nonempty batch of three targets")
    if not np.isfinite(pose).all() or not np.isfinite(u).all():
        raise ValueError("Nonfinite scene or controls")
    quat = u[:, :, 3:7].reshape(-1, 4)
    if not np.allclose(np.linalg.norm(np.vstack([pose[3:], quat]), axis=1), 1, atol=1e-5):
        raise ValueError("Nonunit quaternion")
    world = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
    wrist = Rotation.from_quat(quat, scalar_first=True).as_matrix().reshape(-1, 3, 3, 3)
    official = world.T @ wrist
    rotations = official @ hand.spec["official_from_grasp_rotation"]
    translations = (u[:, :, :3] - pose[:3]) @ world
    q = u[:, :, 7:]
    local = batched_fk(hand, q.reshape(-1, 22)).reshape(-1, 3, 21, 3)
    points = local @ rotations.swapaxes(-1, -2) + translations[:, :, None, :]
    depth = np.asarray(measure_depth(official[:, 1], translations[:, 1])).reshape(len(u), 1)
    if np.any(depth < 0):
        raise ValueError("Negative palm distance")
    labels = dict(R=rotations, t=translations, q=q, keypoints_gt=points,
                  grasp_direction_cmd=official[:, 1, :, 2], h32=depth)
    result = {key: value.astype(np.float32) for key, value in labels.items()}
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError("Nonfinite training label")
    return result
