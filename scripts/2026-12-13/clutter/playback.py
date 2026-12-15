"""Public MuJoCo replay wrapper. The saved controls are actual scalar-first free wrist + 22 MJCF joints."""

import ctypes as ct
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Slerp
from world import assemble, rotation, vertices

LABELS = [
    "extracted",
    "simulation_fault",
    "blocked_entry",
    "container_contact",
    "neighbor_contact",
    "no_grip",
    "relative_slip",
    "not_clear",
    "multiple_pick",
    "lost_grip",
    "deep_contact",
    "self_collision",
]
STRESS = 500
METRICS = [
    "bin_penetration_m",
    "neighbor_penetration_m",
    "approach_penetration_m",
    "relative_shift_m",
    "relative_angle_deg",
    "rim_clearance_m",
    "neighbor_shift_m",
    "neighbor_angle_deg",
    "terminal_links",
    "vertical_lift_m",
    "worst_axis_clearance_m",
    "target_penetration_m",
    "self_penetration_m",
]
ptr = ct.c_void_p
i32 = ct.c_int
f64 = ct.c_double


def addr(x):
    return x.ctypes.data


def d64(x):
    return np.ascontiguousarray(x, dtype=np.float64)


@lru_cache(1)
def native(path):
    lib = ct.CDLL(str(path))
    if not lib.check_version():
        raise RuntimeError("Rebuild replay.so for this MuJoCo ABI")
    lib.screen.argtypes = [ptr, ptr, ptr, i32, ptr, ptr, i32, ptr, ptr]
    lib.execute.argtypes = [
        ptr,
        ptr,
        ptr,
        ptr,
        i32,
        i32,
        ptr,
        ptr,
        i32,
        i32,
        i32,
        f64,
        ptr,
        i32,
        ptr,
        ptr,
        ptr,
        ptr,
        i32,
    ]
    return lib


def command_path(poses, entry, lift):
    a, b, c = poses

    def segment(a, b, n):
        f = np.arange(1, n + 1) / n
        z = a[None] + (b - a)[None] * f[:, None]
        z[:, 3:7] = Slerp([0.0, 1.0], rotation(np.stack([a[3:7], b[3:7]])))(f).as_quat(
            scalar_first=True
        )
        return z

    na = max(15, int(np.ceil(entry / 0.010)))
    nl = max(24, int(np.ceil(lift / 0.007)))
    approach = np.tile(a, (na + 1, 1))
    u = np.linspace(0.0, 1.0, na + 1)
    approach[:, 2] += entry * (1.0 - u * u * (3.0 - 2.0 * u))
    exit = np.tile(c, (nl + 10, 1))
    u = np.minimum(1.0, np.arange(1, nl + 11) / nl)
    exit[:, 2] += lift * u * u * (3.0 - 2.0 * u)
    cmd = np.concatenate([approach, segment(a, b, 20), segment(b, c, 5), exit])
    return d64(cmd), np.array([na, na + 20, na + 25, na + 25 + nl, len(cmd) - 1], dtype=np.int32)


class Replay:
    def __init__(self, scene, items, meshes, hand, lib):
        self.lib = native(lib)
        self.scene = scene
        self.m, self.cls = assemble(items, scene["bin"], meshes, hand)
        self.d = mj.MjData(self.m)
        self.branch = mj.MjData(self.m)
        self.obj = d64(scene["settled"])
        assert self.obj.shape == (len(items), 7) and self.m.nq == 29 + 7 * len(items)
        self.hulls = [
            d64(np.concatenate([a, b]))
            for a, b in zip(vertices(items, meshes), vertices(items, meshes, True))
        ]
        self.rim = scene["bin"]["height"]

    def screen(self, j, poses, entry):
        m, d = self.m, self.d
        poses = d64(poses)
        entry = d64(entry)
        assert poses.shape == (len(entry), 3, 29) and entry.ndim == 1 and 0 <= j < len(self.obj)
        out = np.zeros((len(poses), 4))
        status = self.lib.screen(
            m._address,
            d._address,
            addr(self.cls),
            j + 1,
            addr(self.obj),
            addr(poses),
            len(poses),
            addr(entry),
            addr(out),
        )
        if status:
            raise RuntimeError(("screen", status))
        return out

    def execute(self, j, controls, entry, lift):
        m, d = self.m, self.d
        assert 0 <= j < len(self.obj) and np.shape(controls) == (3, 29)
        assert 0.015 <= entry < 2 and 0.08 <= lift < 2 and np.isfinite(controls).all()
        cmd, timing = command_path(d64(controls), entry, lift)
        frames = np.empty((len(cmd), m.nq), dtype="f4")
        written = np.zeros(1, "i4")
        metrics = np.zeros(len(METRICS), "f8")
        axes = np.full(6, -1, dtype="i4")
        v = self.hulls[j]
        body = m.body(f"obj{j}").id
        code = self.lib.execute(
            m._address,
            d._address,
            self.branch._address,
            addr(self.cls),
            j + 1,
            body,
            addr(self.obj),
            addr(cmd),
            len(cmd),
            int(timing[0]),
            int(timing[2]),
            self.rim,
            addr(v),
            len(v),
            addr(metrics),
            addr(frames),
            addr(written),
            addr(axes),
            STRESS,
        )
        if code == 1 or not 1 <= written[0] <= len(cmd) or not np.isfinite(metrics).all():
            raise RuntimeError("invalid dynamics")
        return code, metrics, axes, timing, frames[: written[0]].copy()
