import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from DexGrasp.data.generation.tabletop_t1 import grasp_pipeline as fast, records, selection
from DexGrasp.models.tabletop_selector import grasp_geometry


class PipelineTest(unittest.TestCase):
    def test_grasp_admission_and_nan_contract(self):
        q = np.full((3, 3, 29), np.nan, np.float32)
        q[:, 1] = 0
        q[:2, 1, 3] = 1
        q[1, 1, 0] = np.nan
        pose = np.array([0, 0, 0, 1, 0, 0, 0])
        hand = SimpleNamespace(spec={"official_from_grasp_rotation": np.eye(3)})
        args = pose, np.arange(22), hand, np.ones(3, bool)
        with patch("DexGrasp.models.tabletop_selector.batched_fk", return_value=np.zeros((1, 21, 3))):
            np.testing.assert_array_equal(grasp_geometry(q[:, 1], *args)[2], [True, False, False])
            self.assertFalse(grasp_geometry(q, *args)[2].any())

    def test_five_poses_overlap_and_restore(self):
        task = dict(dataset="DGN_5k", object_id="o", split="train", scale_code="008", scale=.08,
                    poses=[dict(official_pose_index=i, scene_sha256=str(i)) for i in range(5)])
        poses = records.groups(task, 800)
        cpu_started = threading.Event()
        next_generation = threading.Event()

        def fake_predict(model, conditions, *, steps, candidates, noise):
            # Hold the first CPU chunk until the second pose starts generating.
            which = int(conditions["object_points"][0, 0, 0])
            if which == 1:
                self.assertTrue(cpu_started.wait(5))
                next_generation.set()
                time.sleep(.008)
            self.assertEqual((steps, candidates, len(noise)), (20, 5, 800))
            return noise.reshape(-1, 5, 3, 21, 3)

        def solve(points, directions, order, pose):
            start = time.monotonic()
            if pose[0] == 0 and not cpu_started.is_set():
                cpu_started.set()
                if not next_generation.wait(5):
                    raise RuntimeError("Generation did not overlap the previous pose")
            q = np.zeros((len(points), 29))
            q[:, 3] = 1
            q[:, 0] = points[:, 0, 0]
            return q, np.zeros((len(q), 4)), start, time.monotonic()

        class Selector:
            device = torch.device("cpu")
            def score(self, cloud, q, pose, order, hand, valid):
                assert q.shape[1:] == (29,)
                return dict(logit=q[:, 0], score=-q[:, 0], valid=valid,
                            fk=np.zeros((len(q), 21, 3)), wrist=np.zeros((len(q), 3)))

        def prepare(pose):
            i = pose["official_pose_index"]
            return {"object_points": np.full((1, 3), i)}, [i, 0, 0, 1, 0, 0, 0], [], np.arange(22), 1000

        key = {"selection_policy": fast.POLICY}
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool, \
             patch.object(selection, "predict", fake_predict), patch.object(fast, "solve_grasp_chunk", solve):
            rt = SimpleNamespace(model=torch.nn.Linear(1, 1), selector=Selector(), hand=None, pool=pool)
            dest = Path(tmp)/"selection"
            receipt, seal = selection.seal_scene(dest, key, poses, None,
                build_many=lambda missing: fast.build_many(rt, missing, prepare))
            self.assertEqual((receipt["generated"], receipt["slots"], receipt["selected"]), (4000, 800, 800))
            g, c = [], []
            for p, slots in poses:
                i = p["official_pose_index"]
                x = selection.read_pose(dest/f"pose{i:03d}.npz", dict(key, pose=i, scene_sha256=str(i)), slots)
                np.testing.assert_array_equal(x["keypoints"][:, 1, 0, 0], x["direct_controls"][:, 1, 0])
                self.assertEqual(int(x["ik_frame_attempted"].sum()), 800)
                self.assertEqual(x["generation_batches"][:, 0].tolist(), [800])
                g.extend(x["generation_batches"].tolist())
                c.extend(x["ik_chunks"].tolist())
            self.assertEqual(sum(n for n, _, _ in c), 4000)
            self.assertGreater(fast.busy_seconds(g) + fast.busy_seconds(c) - fast.busy_seconds(g+c), 0)
            self.assertEqual(selection.seal_scene(dest, key, poses, self.fail), (receipt, seal))

    def test_cpu_exception_does_not_publish_or_keep_futures(self):
        with ThreadPoolExecutor(2) as pool, patch.object(fast, "solve_grasp_chunk", side_effect=RuntimeError("IK worker")):
            q = fast.GraspQueue(pool, 1)
            data = dict(keypoints=np.ones((2, 3, 21, 3)), direction=np.ones((2, 3)), native_to_spec=np.arange(22),
                        generation_valid=np.zeros(2, bool), world_from_object=np.zeros(7),
                        ik_frame_attempted=np.zeros((2, 3), bool))
            q.submit(data, np.array([0]))
            with self.assertRaisesRegex(RuntimeError, "IK worker"):
                q.submit(data, np.array([1]))
            q.close()
            self.assertFalse(q.pending)
