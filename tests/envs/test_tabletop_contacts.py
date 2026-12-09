"""Physical contact history at the Tabletop evaluation boundary."""
import unittest

import mujoco
import numpy as np

from DexGrasp.envs.tabletop.protocol import CpuBatch, evaluate


class Scene:
    def __init__(self):
        self._model = mujoco.MjModel.from_xml_string("""
          <mujoco><option gravity="0 0 0"/><worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body><freejoint/><geom type="sphere" size=".02" margin=".005"/></body>
          <body><freejoint/><geom type="sphere" size=".02"/></body>
          </worldbody></mujoco>""")
        self._obj_init_qpos = np.array([0., 0., .019, 1., 0., 0., 0.])
        self.tabletop_categories = np.array([1, 3, 2])
        self.tabletop_identity = {}
        self.tabletop_scene = {"task": dict(type="slide", obj_name="test", axis=np.array([0., 0., 1.]), distance=.1)}

    def get_active_obj_pose(self):
        return self._data.qpos[-7:].copy() if hasattr(self, "_data") else self._obj_init_qpos.copy()

    def set_ctrl(self, target):
        pass

    def set_active_obj_ext_fdir(self, direction):
        pass


class TabletopContacts(unittest.TestCase):
    def test_initial_contact_fails_before_stepping_and_preserves_healthy_neighbors(self):
        host = Scene()
        entries = []
        for name, z in (("clear", .3), ("touch", .019), ("margin", .023)):
            q = np.array([[.3, 0., z, 1., 0., 0., 0.]])
            entries.append(dict(id=name, data=dict(pregrasp_qpos=q, grasp_qpos=q, squeeze_qpos=q)))
        report = evaluate(entries, [host], [0, 0, 0], trace=True)
        clear, touch, margin = report["slide"]
        self.assertEqual(touch["reason"], "pregrasp_hand_table_contact")
        self.assertEqual(len(report["traces"]["touch"]["slide_qpos"]), 1)
        self.assertGreater(len(report["traces"]["clear"]["slide_qpos"]), 1)
        self.assertNotEqual(clear["reason"], touch["reason"])
        self.assertNotEqual(margin["reason"], touch["reason"])
        self.assertEqual(report["counts"]["input"], 3)
        self.assertFalse(report["combined"][1]["passes"])

    def test_support_then_liftoff_then_recontact_is_latched(self):
        host = Scene()
        q = np.array([.3, 0., .3, 1., 0., 0., 0.])
        batch = CpuBatch([host], [0], starts=[q])
        env = batch.envs[0]
        for z, expected in ((.019, False), (.15, False), (.019, True), (.15, True)):
            env._data.qpos[-5] = z
            env._data.qvel[:] = 0
            batch.step(1, contact=True, lifting=True)
            self.assertEqual(bool(batch.lift_recontacts()[0]), expected)
