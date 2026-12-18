"""Model-indexed Sharpa Wave right-hand calibration shared by CPU and GPU."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from ..sharpa_control import EFFORT

# right_sharpa_wave.urdf, joint speed limits in radians/second.
_VELOCITY = {
    "CMC_FE": 11.84076833, "CMC_AA": 11.84076833, "CMC": 35.07416159,
    "MCP_FE": 16.07692878, "MCP_AA": 16.07692878,
    "IP": 11.61831603, "PIP": 11.61831603, "DIP": 14.66594768,
}
_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SCALE = np.repeat([.003, .03, .06], [3, 3, 22])
DT = .020


@dataclass(frozen=True)
class Parameters:
    velocity: np.ndarray
    kp: np.ndarray
    limits: np.ndarray
    palm: int
    group: np.ndarray
    finger: np.ndarray


def _group(name):
    return next((i for i, token in enumerate(_FINGERS) if f"right_{token}_" in name), 5)


def parameters(model):
    """Verify the leading free wrist and 22 direct, ordered position drives."""
    if model.nu != 22 or model.nmocap != 1 or model.nflex or model.nq < 29:
        raise ValueError("Closed-loop grasp requires a rigid Sharpa Wave hand")
    j = model.actuator_trnid[:, 0]
    kp = model.actuator_gainprm[:, 0]
    if not (model.jnt_type[0] == mj.mjtJoint.mjJNT_FREE and
            np.all(model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT) and
            np.array_equal(model.jnt_dofadr[j], np.arange(6, 28)) and
            np.array_equal(model.jnt_qposadr[j], np.arange(7, 29)) and
            np.all(model.actuator_gear[:, 0] == 1) and np.all(model.jnt_limited[j]) and
            np.all(kp > 0) and np.allclose(model.actuator_biasprm[:, 1], -kp)):
        raise ValueError("Unexpected Sharpa joint layout, limits or actuator gains")
    palms = [i for i in range(model.nbody) if model.body(i).name.endswith("right_hand_C_MC")]
    if len(palms) != 1:
        raise ValueError("Expected one Sharpa palm")
    prefix = model.body(palms[0]).name.removesuffix("right_hand_C_MC")
    names = [model.joint(int(i)).name.removeprefix(prefix) for i in j]
    if set(names) != EFFORT.keys():
        raise ValueError("Expected all 22 Sharpa Wave right-hand joint names")
    return Parameters(
        velocity=np.array([_VELOCITY[name.split("_", 2)[2]] for name in names]),
        kp=kp.copy(),
        limits=model.jnt_range[j].T.copy(),
        palm=palms[0],
        group=np.array([_group(model.body(i).name) for i in range(model.nbody)], dtype=np.int32),
        finger=np.array([_group(name) for name in names], dtype=np.int32),
    )
