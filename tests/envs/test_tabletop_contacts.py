"""v4 preserves v1 contact decisions and independent continuation on MuJoCo 4.1."""
import unittest
import os
from unittest.mock import patch

import mujoco
import numpy as np

from DexGrasp.envs.tabletop.protocol import (
    CpuBatch, Protocol, STATE, check_snapshot, contact_summary, evaluate, metrics, slide_plan,
)


class Scene:
    def __init__(self):
        self._model = mujoco.MjModel.from_xml_string("""
          <mujoco><option gravity="0 0 0"/><worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body><freejoint/><geom type="sphere" size=".02" margin=".005"
            priority="1" solref="100 1"/></body>
          <body><freejoint/><geom type="sphere" size=".02"/></body>
          </worldbody></mujoco>""")
        self._obj_init_qpos = np.array([0., 0., .3, 1., 0., 0., 0.])
        self.tabletop_categories = np.array([1, 3, 2])
        self.tabletop_identity = {"protocol": "tabletop-slide-fc/v4"}

    def get_active_obj_pose(self):
        return self._data.qpos[-7:].copy()

    def set_ctrl(self, target):
        self._data.qpos[:7] = target
        self._data.qvel[:6] = 0

    def set_active_obj_ext_fdir(self, direction):
        pass


class TabletopContacts(unittest.TestCase):
    def replay(self, start_z=.3, segment_z=(.3,) * 5):
        host = Scene()
        def q(z):
            return np.array([.3, 0., z, 1., 0., 0., 0.])
        plan = dict(start=q(start_z), segments=[[q(z) for z in segment_z]],
                    forces=[np.zeros(3)], target=host._obj_init_qpos,
                    hold_target=q(segment_z[-1]))
        with patch("DexGrasp.envs.tabletop.protocol.slide_plan", return_value=plan):
            result = evaluate([dict(id="candidate", data={})], [host], [0],
                              backend="cpu", batch_size=6, trace=True)
        return host, result

    def test_v1_initial_and_trajectory_hand_contact_do_not_reject_slide(self):
        for start, segment in ((.019, (.3,) * 5), (.3, (.019, .019, .3, .3, .3))):
            with self.subTest(start=start, segment=segment):
                _, result = self.replay(start, segment)
                self.assertEqual(result["schema"], "dexonomy-tabletop-slide-fc/v4")
                self.assertTrue(result["slide"][0]["passes"])
                self.assertTrue(result["combined"][0]["passes"])
                if start == .3:
                    self.assertGreater(result["slide"][0]["trajectory_table_contact_counts"][1], 0)

    def test_terminal_contact_rejects_every_force_branch_but_not_slide(self):
        _, result = self.replay(.019, (.019,) * 5)
        self.assertTrue(result["slide"][0]["passes"])
        self.assertFalse(result["combined"][0]["passes"])
        self.assertEqual(len(result["directions"]), 6)
        self.assertTrue(all(row["reason"] == "table_recontact" for row in result["directions"]))

    def test_all_six_branches_restore_same_complete_state(self):
        host, result = self.replay()
        saved = result["snapshots"]["candidate"]
        self.assertEqual(set(saved["fields"]), set(STATE))
        self.assertIn("xiquat", saved["fields"])
        self.assertEqual({r["start_snapshot_sha256"] for r in result["directions"]}, {saved["sha256"]})
        for direction in range(6):
            trace = result["traces"]["candidate"][f"fc_{direction}_qpos"]
            np.testing.assert_array_equal(trace[0], saved["fields"]["qpos"])
        batch = CpuBatch([host], [0, 0], snapshots=[saved, saved], candidate_ids=["candidate"] * 2)
        batch.envs[0]._data.qpos[0] += 1
        np.testing.assert_array_equal(batch.envs[1]._data.qpos, saved["fields"]["qpos"])
        with self.assertRaisesRegex(ValueError, "schema/candidate"):
            check_snapshot(dict(saved, schema="dexonomy-tabletop-slide-state/v1"), host, "candidate", batch.backend)
        opposite = "open" if saved["grasp_control"] == "closed" else "closed"
        with patch.dict(os.environ, DEXGRASP_GRASP_CONTROL=opposite):
            with self.assertRaisesRegex(ValueError, "grasp control mismatch"):
                check_snapshot(saved, host, "candidate", batch.backend)
        with self.assertRaisesRegex(ValueError, "one nonempty grasp"):
            batch.begin_grasp(25)

    def test_plan_exposes_lift_boundary_for_quality_diagnostics(self):
        from types import SimpleNamespace
        pose = np.array([0., 0., .1, 1., 0., 0., 0.])
        host = SimpleNamespace(get_active_obj_pose=lambda: pose.copy(),
            tabletop_scene={'task': dict(type='slide', obj_name='object',
                                         axis=np.array([0., 0., 1.]), distance=.1)})
        q = np.r_[pose, np.zeros(22)]
        plan = slide_plan(host, {stage+'_qpos': q for stage in ('pregrasp', 'grasp', 'squeeze')})
        lift = np.concatenate(plan['segments'][plan['lift_start']:])
        self.assertEqual(plan['lift_start'], 2)
        np.testing.assert_allclose(lift[-1][:3] - q[:3], [0., 0., .1])

    def test_contact_threshold_and_pose_thresholds_remain_strict(self):
        for pair in ([-1, 0], [0, -1], [3, 0], [0, 3]):
            with self.assertRaisesRegex(ValueError, "invalid contact geom"):
                contact_summary(np.array([1, 2, 3]), [pair], [0.], 0.)
        flags, near, _ = contact_summary(np.array([1, 2, 3]),
                                        np.array([[0, 1], [0, 2]]), [0., 1e-6], 0.)
        np.testing.assert_array_equal(flags, [1, 0])
        np.testing.assert_array_equal(near, [0, 1])
        target = np.array([0., 0., 0., 1., 0., 0., 0.])
        pose = target.copy(); pose[0] = .05
        self.assertFalse(metrics(target, pose, Protocol())["passes"])
        pose[0] = np.nextafter(.05, 0.)
        self.assertTrue(metrics(target, pose, Protocol())["passes"])
