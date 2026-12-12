"""Exercise actual MuJoCo saturation, including reordered, prefixed drives."""
import unittest

import mujoco
import numpy as np

from DexGrasp.envs.sharpa_control import EFFORT, configure_sharpa


class SharpaControlTest(unittest.TestCase):
    def test_unclipped_targets_with_symmetric_torque_limits(self):
        names = list(EFFORT)
        self.assertEqual(len(names), 22)
        bodies = "".join(
            f'<body><joint name="hand-{name}" range="-0.1 0.1"/>'
            '<geom type="sphere" size=".01"/></body>' for name in names
        )
        drives = "".join(
            f'<position joint="hand-{name}" kp="1" inheritrange="1"/>'
            for name in reversed(names)
        )
        model = mujoco.MjModel.from_xml_string(
            f'<mujoco><compiler angle="radian"/><worldbody>{bodies}</worldbody>'
            f'<actuator>{drives}</actuator></mujoco>'
        )
        stops = model.jnt_range.copy()
        configure_sharpa(model, "hand-")
        np.testing.assert_array_equal(model.jnt_range, stops)
        self.assertTrue(model.jnt_limited.all())
        self.assertFalse(model.actuator_ctrllimited.any())
        self.assertTrue(model.actuator_forcelimited.all())
        data = mujoco.MjData(model)
        caps = np.array([EFFORT[name] for name in reversed(names)])
        for target in (-10., -.15, .15, 10.):
            data.ctrl[:] = target
            mujoco.mj_forward(model, data)
            np.testing.assert_allclose(data.actuator_force, np.clip(target, -caps, caps))
            np.testing.assert_allclose(data.qfrc_actuator, data.actuator_force[::-1])
        self.assertEqual(caps[names[::-1].index("right_index_DIP")], .189369)
