"""Native CPU feedback integration with a synthetic hand, no external assets."""
import os
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from DexGrasp.envs.closed_loop.replay import for_host
from DexGrasp.envs.dexonomy.physics import MuJoCo_EvalCfg, MuJoCo_EvalEnv
from DexGrasp.envs.sharpa_control import EFFORT, configure_sharpa
from DexGrasp.envs.tabletop.protocol import CpuBatch
from DexGrasp.evaluation import tiny_physics


def scene():
    # Test the actuator and freejoint layout, without vendor meshes or a real grasp.
    fingers = "".join(
        f'<body><joint name="{name}" range="-1 1"/><geom size=".005" mass=".1" '
        'contype="0" conaffinity="0"/></body>' for name in EFFORT
    )
    actuators = "".join(f'<position joint="{name}" kp="1"/>' for name in EFFORT)
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <compiler angle="radian"/>
      <option timestep=".004" gravity="0 0 0" cone="elliptic"/>
      <worldbody>
        <geom type="plane" size="1 1 .01"/>
        <body name="right_hand_C_MC"><freejoint/><geom size=".01"/>{fingers}</body>
        <body mocap="true"/>
        <body name="object"><freejoint/><geom size=".02" mass=".1"/></body>
      </worldbody>
      <actuator>{actuators}</actuator>
      <keyframe><key/></keyframe>
    </mujoco>''')
    configure_sharpa(model)
    host = MuJoCo_EvalEnv.__new__(MuJoCo_EvalEnv)
    host._model, host._data = model, mujoco.MjData(model)
    host._cfg = MuJoCo_EvalCfg(physics_profile="native")
    host._obj_active_bodyid = model.body("object").id
    host._obj_init_qpos = np.array([0., 0., .1, 1., 0., 0., 0.])
    host._hand_qpos2ctrl_mat = np.eye(22, 28, 6)
    start = np.r_[.4, 0., .3, 1., 0., 0., 0., np.zeros(22)]
    return host, start


class GraspReplayTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, DEXGRASP_GRASP_CONTROL="closed"))
        self.host, self.pre = scene()

    def test_contact_categories_and_mode(self):
        host = self.host
        policy = for_host(host, self.pre, 25)
        self.assertEqual(policy.categories[0], 0)
        self.assertEqual(policy.categories[1], 3)
        self.assertEqual(policy.categories[-1], 2)
        self.assertAlmostEqual(policy.weight, .98)
        with patch.dict(os.environ, DEXGRASP_GRASP_CONTROL="open"):
            self.assertIsNone(for_host(host, self.pre, 25))

    def test_lift_and_hold_preserve_corrected_endpoints_per_world(self):
        batch = CpuBatch([self.host], [0, 0], starts=[self.pre, self.pre])
        refs = np.stack([self.pre, self.pre])
        refs[:, 7] = [2, -2]
        refs[:, 2] += .03
        initial = refs.copy()
        batch.begin_grasp(2)
        with self.assertRaises(RuntimeError):
            batch.control(refs, lift=True)
        for _ in range(2):
            batch.control(refs)
            batch.step(5)
        anchors = np.stack([env._data.ctrl.copy() for env in batch.envs])
        self.assertTrue(0 < anchors[0, 0] < 1 and -1 < anchors[1, 0] < 0)
        z = np.array([env._data.mocap_pos[0, 2] for env in batch.envs])
        for dz in (.01, .05, .10):
            lift = refs.copy()
            lift[:, 2] += dz
            batch.control(lift, lift=True)
            batch.step(5)
            np.testing.assert_array_equal(batch.hold_targets()[:, 7:], anchors)
            np.testing.assert_allclose(batch.hold_targets()[:, 2], z + dz)
        np.testing.assert_array_equal(refs, initial)
        with self.assertRaises(RuntimeError):
            batch.control(refs)
        self.assertEqual([c.tick for c in batch.controllers], [2, 2])

    def test_floating_fixed_and_ramp_share_feedback_prefix(self):
        q = np.tile(self.pre, (3, 1))
        q[1:, 7] = [.3, 2.]
        host = self.host
        for protocol in (tiny_physics.FIXED, tiny_physics.PROTOCOL_VERSION):
            tiny_physics.native_direction(host, q, protocol, 0)
            cmd = host._data.ctrl.copy()
            self.assertLessEqual(cmd[0], 1.)
            tiny_physics.native_direction(host, q, protocol, 1)
            np.testing.assert_array_equal(host._data.ctrl, cmd)
            tiny_physics.native_direction(host, q, protocol, 0, closed_loop=False)
            np.testing.assert_allclose(host._data.ctrl, q[-1, 7:])
