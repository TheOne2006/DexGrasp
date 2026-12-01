import json
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dexgrasp.data.generation.config import sha256
from dexgrasp.data.generation.init.candidate_ik import create_pool, decode_batch
from dexgrasp.geometry.hand import URDFHand
from helpers import hand_fixture


class CandidateIKTest(unittest.TestCase):
    def test_reused_pool_preserves_ids_failures_and_poses(self):
        with TemporaryDirectory() as temp:
            path = hand_fixture(temp)
            spec = json.loads(path.read_text())
            spec['official_from_grasp_rotation'] = np.eye(3).tolist()
            path.write_text(json.dumps(spec))
            hand = URDFHand(path)
            assets = dict(spec=dict(path=str(path), sha256=sha256(path)),
                          urdf_sha256=sha256(hand.urdf_path))
            good = np.stack([hand.fk(np.zeros(22))] * 3)
            nonfinite = good.copy()
            nonfinite[0, 0, 0] = np.nan
            degenerate = np.zeros_like(good)
            names = ['good', 'nonfinite', 'degenerate', 'repeat']
            inputs = [good, nonfinite, degenerate, good]
            directions = [[0., 0., 1.]] * len(names)
            with create_pool(2, assets) as pool:
                rows = list(decode_batch(pool, names[:3], inputs[:3], directions[:3], np.eye(3), np.zeros(3)))
                rows.extend(decode_batch(pool, names[3:], inputs[3:], directions[3:], np.eye(3), np.zeros(3)))
            self.assertEqual([r[0] for r in rows], names)
            self.assertTrue(all(stage['ik_success'] for stage in rows[0][1]['stages'].values()))
            np.testing.assert_array_equal(rows[0][2]['q'], rows[3][2]['q'])
            self.assertEqual(rows[1][1]['reason'], 'nonfinite_keypoints')
            self.assertEqual(rows[2][1]['status'], 'UNKNOWN')
            self.assertIsNone(rows[1][2])
            self.assertIsNone(rows[2][2])
