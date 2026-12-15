"""Deterministic MJCF assembly. SI, scalar-first quaternion, free wrist then six unconstrained objects."""

from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from containers import solids
from scipy.spatial.transform import Rotation


@lru_cache(256)
def mesh(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def rotation(q):
    return Rotation.from_quat(q, scalar_first=True)


def transform(p, q):
    return rotation(q[3:]).apply(p) + q[:3]


@lru_cache(2)
def template(hand_xml):
    s = mj.MjSpec()
    s.option.timestep = 0.004 if hand_xml else 0.002
    s.option.gravity[:] = [0, 0, -9.8]
    s.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    s.option.noslip_iterations = 0
    s.option.tolerance = 1e-8
    s.memory = 32 * 1024**2
    if hand_xml:
        src = mj.MjSpec.from_file(str(hand_xml))
        path = Path(hand_xml).resolve().parent / src.meshdir
        for m in src.meshes:
            m.file = str(path / m.file)
        src.meshdir = ""
        for j in src.joints:
            j.margin = 0.1
        for g in src.geoms:
            g.solimp[:3] = [0.5, 0.99, 0.0001]
            g.solref[:2] = [0.005, 1]
            g.margin = 0
            g.friction[:2] = [0.6, 0.02]
            g.condim = 4
        body = s.worldbody.add_frame().attach_body(src.worldbody, "hand-", "")
        body.add_freejoint(name="wrist")
        s.worldbody.add_body(name="driver", mocap=True)
        s.add_equality(
            type=mj.mjtEq.mjEQ_WELD,
            name1="driver",
            name2="hand-world",
            objtype=mj.mjtObj.mjOBJ_BODY,
            solimp=[0.9, 0.95, 0.001, 0.5, 2],
            data=[0] * 10 + [1] + [0] * (mj.mjNEQDATA - 11),
        )
    return s


def assemble(items, bin, mesh_dir, hand_xml=None):
    s = template(hand_xml).copy()
    parts = list(solids(bin))
    for i, part in enumerate(parts):
        name = f"border{i}"
        if np.ndim(part) == 1:
            a = part[6]
            s.worldbody.add_geom(
                name=name,
                type=mj.mjtGeom.mjGEOM_BOX,
                pos=part[:3],
                size=part[3:6],
                quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)],
                condim=4,
                friction=[0.6, 0.02, 0.0001],
            )
        else:
            s.add_mesh(
                name=name, uservert=np.ravel(part), inertia=mj.mjtMeshInertia.mjMESH_INERTIA_CONVEX
            )
            s.worldbody.add_geom(
                name=name,
                type=mj.mjtGeom.mjGEOM_MESH,
                meshname=name,
                condim=4,
                friction=[0.6, 0.02, 0.0001],
            )
    for j, o in enumerate(items):
        m = mesh(Path(mesh_dir) / (o["sha"] + ".npz"))
        b = s.worldbody.add_body(name=f"obj{j}", pos=[0.0, 0.0, 0.4 + 0.45 * j])
        b.add_freejoint(name=f"free{j}")
        factor = float(o["scale"]) / 100
        for i, mass in enumerate(0.1 * m["vol"] / m["vol"].sum()):
            name = f"piece{j}_{i}"
            pts = m["cv"][m["offset"][i] : m["offset"][i + 1]] * factor
            s.add_mesh(name=name, uservert=pts.ravel(), inertia=mj.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
            b.add_geom(
                name=name,
                type=mj.mjtGeom.mjGEOM_MESH,
                meshname=name,
                mass=float(mass),
                friction=[0.6, 0.02, 0.0001],
                condim=4,
            )
    model = s.compile()
    if model.nq != 7 * len(items) + (29 if hand_xml else 0):
        raise ValueError("unexpected topology")
    if hand_xml:
        assert model.nu == 22 and model.nmocap == 1
        assert np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 23))
        assert np.allclose(model.actuator_gear[:, 0], 1)
    # Positive labels are one-based instances. 0 floor, -1 side walls, -2 hand.
    types = np.full(model.ngeom, -2, dtype=np.int32)
    for i, _ in enumerate(parts):
        types[model.geom(f"border{i}").id] = 0 if i == 0 else -1
    for j in range(len(items)):
        b = model.body(f"obj{j}")
        types[model.geom_bodyid == b.id] = 1 + j
        if not np.isclose(b.mass[0], 0.1, atol=0.00001):
            raise ValueError("unexpected object mass")
    return model, types


def vertices(items, mesh_dir, visual=False):
    return [
        np.asarray(mesh(Path(mesh_dir) / (o["sha"] + ".npz"))["v" if visual else "cv"], float)
        * (float(o["scale"]) / 100)
        for o in items
    ]


def controllers(local, object_pose):
    m = rotation(object_pose[3:])
    q = local.copy().astype(float)
    sizes = q.shape
    q = q.reshape(-1, 29)
    q[:, :3] = m.apply(q[:, :3]) + object_pose[:3]
    q[:, 3:7] = (m * rotation(q[:, 3:7])).as_quat(scalar_first=True)
    return q.reshape(sizes)
