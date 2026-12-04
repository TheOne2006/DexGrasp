import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from DexGrasp.envs.tabletop.quality import relative_pose, error, score


class TabletopQualityTest(unittest.TestCase):
    def test_relative_frame_and_common_rotation(self):
        def state(offset, rot, slip):
            hand = np.r_[offset,rot.as_quat(scalar_first=True)]
            obj = np.r_[offset+rot.apply([.1+slip,0,0]),rot.as_quat(scalar_first=True)]
            return np.r_[hand,np.zeros(22),obj][None]
        baseline = relative_pose(state(np.zeros(3), Rotation.identity(), 0))
        moved = relative_pose(state(np.array([.2,.3,.4]), Rotation.from_euler('z',.7), .051))
        distance, angle = error(baseline,moved)
        self.assertAlmostEqual(distance[0],.051)
        self.assertAlmostEqual(angle[0],0.)

    def test_score_states(self):
        self.assertEqual(score(dict(lift=dict(status='FAILED'))),0)
        for status in ('INVALID','UNKNOWN'):
            self.assertIsNone(score(dict(lift=dict(status=status))))
