"""Resolve the catalog's original slide scene and sample T1 inputs in the object frame."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from DexGrasp.artifacts import sha256
from DexGrasp.geometry.mesh import load_mesh
from DexGrasp.evaluation.tiny_tabletop import observation
from DexGrasp.envs.dexonomy.util.file_util import load_scene_cfg
from DexGrasp.envs.sharpa_control import CONTROL_POLICY, EFFORT


@contextmanager
def bound_scene(task, pose):
    source = Path(pose["scene"])
    if sha256(source) != pose["scene_sha256"]:
        raise ValueError(f"Stable pose SHA differs for {source}")
    raw = load_scene_cfg(str(source))
    name = task["object_id"]
    target = raw["scene"][name]
    if (raw["task"]["obj_name"] != name or not np.allclose(target["scale"], task["scale"],
            atol=1e-7, rtol=0) or len(raw["scene"]) != 2):
        raise ValueError("Scene object, scale or table differs from catalog")
    # Replace only the absolute object asset prefix restored on this machine.
    mesh = Path(task["mesh"]).resolve(strict=True)
    original = Path(target["file_path"])
    old_root, root = original.parent.parent, mesh.parent.parent
    if original.relative_to(old_root) != mesh.relative_to(root) or root.name != name:
        raise ValueError("Unexpected relative object mesh binding")
    assets = {key: root/Path(value).relative_to(old_root)
              for key,value in target.items() if key.endswith("_path")}
    if task["dataset"] == "DGN_5k" and not assets["xml_path"].is_file() and not task.get("asset_paths"):
        # Existing per-scale portable DGN object assets from the native MuJoCo production.
        # Only paths are taken from this asset manifest. Pose/table/task are the official slide scene.
        converted = root.parents[2]/"converted"/f"{name}_scale{task['scale_code']}"/"stability_scene.npy"
        portable = load_scene_cfg(str(converted))["scene"][name]
        if (Path(portable["file_path"]).resolve(strict=True) != mesh or
                not np.allclose(portable["scale"],task["scale"],atol=1e-7,rtol=0)):
            raise ValueError("Converted native assets differ from the frozen object binding")
        assets.update({key:Path(portable[key]) for key in ("xml_path","info_path","urdf_path")})
    for key, value in task.get("asset_paths", {}).items():
        if key not in ("xml_path","info_path","urdf_path"):
            raise ValueError("Unexpected object asset override")
        assets[key] = Path(value)
    with TemporaryDirectory(prefix="dexgrasp-tabletop-scene-") as tmp:
        for key,path in assets.items():
            target[key] = str(path.resolve(strict=True))
        path = Path(tmp)/source.name
        np.save(path, raw)
        yield str(path), raw


def scene_inputs(task, pose, raw, geometry):
    name = task["object_id"]
    obj = raw["scene"][name]
    world_pose = np.asarray(obj["pose"], dtype=float)
    rotation = Rotation.from_quat(world_pose[3:], scalar_first=True).as_matrix()
    seed_string = f'{task["dataset"]}/{name}/{task["scale_code"]}/{pose["official_pose_index"]}'
    seed = int.from_bytes(hashlib.sha256(seed_string.encode()).digest()[:8], "big")
    v, f = geometry
    cloud = observation((v*task["scale"], f), raw, world_pose[:3], rotation,
                        .2, np.random.default_rng(seed))
    return cloud, seed


def mesh_geometry(task):
    if sha256(task["mesh"]) != task["mesh_sha256"]:
        raise ValueError("Scene mesh digest differs from frozen catalog")
    return load_mesh(task["mesh"])


def physical_settings(host, evaluating):
    import mujoco
    m = host._model
    joints = m.actuator_trnid[:,0]
    names = [m.joint(int(j)).name.removeprefix(host._cfg.hand_prefix) for j in joints]
    caps = np.array([EFFORT[n] for n in names])
    enabled = not bool(int(m.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY))
    if (set(names) != set(EFFORT) or len(names) != 22 or not np.all(m.jnt_limited[joints])
            or not m.actuator_forcelimited.all() or m.actuator_ctrllimited.any()
            or not np.array_equal(m.actuator_forcerange, np.column_stack((-caps,caps)))
            or bool(host._cfg.obj_freejoint) != evaluating
            or enabled != evaluating or (evaluating and not np.allclose(m.opt.gravity, [0.,0.,-9.8]))):
        raise ValueError("Unexpected compiled Sharpa torque, joint or gravity settings")
    return dict(control_policy=CONTROL_POLICY, gravity_enabled=enabled, gravity=m.opt.gravity.tolist(),
                object_freejoint=bool(host._cfg.obj_freejoint), actuator_order=names, actuator_forcerange_Nm=m.actuator_forcerange.tolist(),
                mechanical_limited=m.jnt_limited[joints].tolist(), ctrl_limited=m.actuator_ctrllimited.tolist(),
                force_limited=m.actuator_forcelimited.tolist(), dt=float(m.opt.timestep))
