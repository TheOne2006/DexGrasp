"""Sharpa Wave right hand, scheme C. Limits in N m for direct joint drives."""

CONTROL_POLICY = "sharpa-squeeze-c/v1"

# sharpa-robotics/sharpa-urdf-usd-xml@87de65dc, wave_01/right_sharpa_wave
# URDF effort and USD angular drive maxForce agree for all 22 joints.
EFFORT = {
    "right_thumb_CMC_FE": 3.3,
    "right_thumb_CMC_AA": 3.3,
    "right_thumb_IP": 0.638,
    "right_pinky_CMC": 0.5285,
}
for finger in ("thumb", "index", "middle", "ring", "pinky"):
    EFFORT[f"right_{finger}_MCP_FE"] = 1.864
    EFFORT[f"right_{finger}_MCP_AA"] = 1.864
    if finger != "thumb":
        EFFORT[f"right_{finger}_PIP"] = 0.638
        EFFORT[f"right_{finger}_DIP"] = 0.189369


def configure_sharpa(model, prefix=""):
    """Keep mechanical stops. Allow position overdrive and bound delivered torque."""
    import mujoco
    import numpy as np

    if model.nu != 22 and not any(model.joint(i).name.removeprefix(prefix) in EFFORT
                                  for i in range(model.njnt)):
        return  # Unrelated hands and actuator-free test scenes.
    if not np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT):
        raise ValueError("Expected direct joint transmissions for Sharpa")
    joints = model.actuator_trnid[:, 0]
    names = [model.joint(int(j)).name.removeprefix(prefix) for j in joints]
    if len(names) != len(EFFORT) or set(names) != EFFORT.keys():
        raise ValueError("Expected one direct drive per Sharpa right hand joint")
    if not np.all(model.actuator_gear[:, 0] == 1) or not np.all(model.jnt_limited[joints]):
        raise ValueError("Sharpa scheme C requires mechanically limited, unit-gear joints")
    caps = np.array([EFFORT[name] for name in names])
    model.actuator_forcerange[:] = np.column_stack((-caps, caps))
    model.actuator_forcelimited[:] = True
    # Pregrasp and grasp are bounded by IK. Keep ctrlrange for diagnostics.
    model.actuator_ctrllimited[:] = False
