"""Public MuJoCo replay wrapper. The saved controls are actual scalar-first free wrist + 22 MJCF joints."""

import ctypes as ct
import hashlib
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Slerp
from world import assemble, rotation, vertices

# Published CPU tools include this exact controller without the training tree.
if (Path(__file__).parent / "_clutter_cpu").is_dir():
    from _clutter_cpu.closed_loop import enabled, mode
    from _clutter_cpu.closed_loop.cpu import Controller
    from _clutter_cpu.closed_loop._native import prepare_replay
else:
    from DexGrasp.envs.closed_loop import enabled, mode
    from DexGrasp.envs.closed_loop.cpu import Controller
    from DexGrasp.envs.closed_loop._native import prepare_replay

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
Feedback = ct.CFUNCTYPE(i32, i32, ct.POINTER(f64), ct.POINTER(f64))


def addr(x):
    return x.ctypes.data


def d64(x):
    return np.ascontiguousarray(x, dtype=np.float64)


def native(path):
    return _library(Path(path).resolve(), enabled())


@lru_cache(maxsize=4)
def _library(path, closed_loop):
    try:
        lib = ct.CDLL(str(path))
        ready = (lib.check_version() and hasattr(lib, "screen") and hasattr(lib, "execute")
                 and (not closed_loop or hasattr(lib, "execute_controlled")))
    except (AttributeError, OSError):
        ready = False
    if not ready:
        # The work directory may still contain a pre-feedback binary. Never
        # overwrite it or silently disable control in a closed-loop run.
        lib = prepare_replay(Path(__file__).with_name("replay.cpp"))
        if not lib.check_version() or not hasattr(lib, "execute_controlled"):
            raise RuntimeError("Clutter feedback rollout ABI mismatch")
    lib.fingerprint = hashlib.sha256(Path(lib._name).read_bytes()).hexdigest()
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
    if hasattr(lib, "execute_controlled"):
        lib.execute_controlled.argtypes = [*lib.execute.argtypes, Feedback]
    return lib


def require_control(result):
    """Historical archives predate the execution-policy tag and used open loop."""
    stored = str(result.get("grasp_control", "open"))
    if stored != mode():
        raise ValueError(f"Cached Clutter replay was {stored}, requested {mode()}. Use a new run directory.")


def recorded_closed(phase):
    """Reconstruct a saved trajectory using the policy that originally produced it."""
    lengths = tuple(np.diff(phase[:3]))
    if lengths not in ((10, 10), (20, 5)):
        raise ValueError(f"Unknown Clutter schedule {lengths}")
    return lengths == (10, 10)


def command_path(poses, entry, lift, *, closed_loop=False):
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
    if closed_loop:
        # The selected Clutter controller was calibrated on two equal 200 ms segments.
        def calibrated(x, y):
            times = np.linspace(0, 1, 11)
            refs = np.linspace(x, y, 11)[1:]
            refs[:, :3] = np.linspace(x[:3], y[:3], 11)[1:]
            refs[:, 3:7] = Slerp([0, 1], rotation(np.stack([x[3:7], y[3:7]])))(
                times
            )[1:].as_quat(scalar_first=True)
            return refs

        ab, bc = calibrated(a, b), calibrated(b, c)
    else:
        ab, bc = segment(a, b, 20), segment(b, c, 5)
    cmd = np.concatenate([approach, ab, bc, exit])
    squeeze = na + len(ab) + len(bc)
    return d64(cmd), np.array([na, na + len(ab), squeeze, squeeze + nl, len(cmd) - 1], dtype=np.int32)


def _feedback(sim, target, body, initial, errors):
    tags = np.select([sim.cls == -2, sim.cls == target + 1], [3, 2], default=0)
    controller = Controller(sim.m, sim.d, initial, tags, sim.m.body_subtreemass[body],
                            ticks=20, body=body)

    @Feedback
    def update(tick, source, destination):
        try:
            ref = np.ctypeslib.as_array(source, shape=(29,))
            out = np.ctypeslib.as_array(destination, shape=(29,))
            out[:] = controller.entry(ref) if tick <= 0 else controller.step(ref)
            return 0
        except BaseException as error:
            errors.append(error)
            return 1
    return update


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

    def execute(self, j, controls, entry, lift, *, closed_loop=None):
        m, d = self.m, self.d
        assert 0 <= j < len(self.obj) and np.shape(controls) == (3, 29)
        assert 0.015 <= entry < 2 and 0.08 <= lift < 2 and np.isfinite(controls).all()
        if closed_loop is None:
            closed_loop = enabled()
        cmd, timing = command_path(d64(controls), entry, lift, closed_loop=closed_loop)
        frames = np.empty((len(cmd), m.nq), dtype="f4")
        written = np.zeros(1, "i4")
        metrics = np.zeros(len(METRICS), "f8")
        axes = np.full(6, -1, dtype="i4")
        v = self.hulls[j]
        body = m.body(f"obj{j}").id
        args = (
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
        if closed_loop:
            if not hasattr(self.lib, "execute_controlled"):
                self.lib = _library(Path(self.lib._name), True)
            errors = []
            update = _feedback(self, j, body, cmd[0], errors)
            code = self.lib.execute_controlled(*args, update)
            if errors:
                raise errors[0]
        else:
            code = self.lib.execute(*args)
        if code == 1 or not 1 <= written[0] <= len(cmd) or not np.isfinite(metrics).all():
            raise RuntimeError("invalid dynamics")
        return code, metrics, axes, timing, frames[: written[0]].copy()
