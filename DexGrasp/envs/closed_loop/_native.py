"""Cache CPU control and rollout builds by compiler, ISA, source and MuJoCo ABI."""
import ctypes as ct
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj


class State(ct.Structure):
    _fields_ = [
        ("q", ct.c_double * 29), ("last", ct.c_double * 28), ("bias", ct.c_double * 22),
        ("filtered", ct.c_double * 6), ("integral", ct.c_double * 6), ("stalled", ct.c_double),
        ("previous", ct.c_ubyte * 6),
    ]


def _build(replay=None):
    if mj.mj_versionString() != "4.1.0":
        raise RuntimeError("The closed-loop CPU backend requires MuJoCo 4.1.0")
    pkg = Path(mj.__file__).resolve().parent
    root = Path(__file__).parent if replay is None else replay.parent
    compiler = os.environ.get("CXX", "g++")
    flags = [compiler, "-O3", "-std=c++17", "-Wall", "-Wextra", "-fPIC", "-I" + str(pkg / "include")]
    units = ({"ip": ["-march=native", "-fno-math-errno"], "feedback": ["-ffp-contract=off"]}
             if replay is None else {replay.stem: []})
    # Keep matrix assembly uncontracted. The IP solver was calibrated with
    # native contraction enabled, so these must be separate translation units.
    features = subprocess.check_output([compiler, "-march=native", "-dM", "-E", "-x", "c++", "-"],
                                       input=b"")
    digest = hashlib.sha256(features + repr((flags, units)).encode() + Path(__file__).read_bytes())
    digest.update(mj.mj_versionString().encode())
    for source in [*(root / (name + ".cpp") for name in units), *sorted(root.glob("*.h"))]:
        digest.update(source.read_bytes())
    base = Path(os.environ.get("DEXGRASP_CONTROL_CACHE", tempfile.gettempdir()))
    cache = base / f"dexgrasp-control-{os.getuid()}"
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = cache.lstat()
    if cache.is_symlink() or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError(f"Expected a private controller cache at {cache}")
    target = cache / (digest.hexdigest() + ".so")
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                objs = []
                for name, extra in units.items():
                    obj = Path(temp) / (name + ".o")
                    subprocess.run([*flags, *extra, "-c", root / (name + ".cpp"), "-o", obj], check=True)
                    objs.append(obj)
                lib = Path(temp) / "controller.so"
                subprocess.run([compiler, "-shared", *objs, pkg / "libmujoco.so.4.1.0",
                                "-Wl,-rpath," + str(pkg), "-o", lib], check=True)
                lib.replace(target)
    return ct.CDLL(str(target))


@lru_cache(maxsize=2)
def prepare_replay(source):
    """Build a missing or old Clutter callback ABI without touching the supplied library."""
    return _build(Path(source).resolve())


@lru_cache(maxsize=1)
def prepare():
    """Optionally call before forking to avoid any compiler startup on the hot path."""
    lib = _build()
    p, i = ct.c_void_p, ct.c_int
    lib.feedback_size.argtypes = []
    if lib.feedback_size() != ct.sizeof(State):
        raise RuntimeError("Closed-loop CPU backend ABI mismatch")
    lib.feedback.argtypes = [p] * 15 + [i] + [p] * 5 + [i, i, ct.c_double]
    lib.advance_control.argtypes = [p] * 3
    lib.advance_control.restype = None
    lib.point_jac.argtypes = [p, p, i, i, p, p, p]
    lib.prepare.argtypes = [i] * 3 + [p] * 9
    lib.solve.argtypes = [i] * 3 + [p] * 12 + [ct.c_double, p, p]
    return lib
