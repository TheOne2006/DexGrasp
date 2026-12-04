import unittest
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation

from DexGrasp.data.generation.tabletop.scenes import observation
from DexGrasp.data.generation.floating.sampling import samples


class StablePoseTest(unittest.TestCase):
    def test_rotation_and_uniform_budget(self):
        scene = dict(dataset='d',object_id='o',scale_code='01',poses=[dict(official_pose_index=i) for i in [3,5,7]])
        cfg = dict(seed=42,directions='uniform_sphere',directions_per_scene=200,samples_per_direction=1,pool_mode='tabletop')
        for r, smaller in [(1,7),(2,3),(3,5)]:
            rows = list(samples(scene,dict(cfg,pool_round=r)))
            counts = Counter(x['official_pose_index'] for x in rows)
            self.assertEqual(counts[smaller],66)
            self.assertEqual(sorted(counts.values()), [66,67,67])
            self.assertEqual(len(set(x['id'] for x in rows)),200)

    def test_real_plane_in_input_frame(self):
        target = (np.eye(3), np.array([[0,1,2]]))
        origin = np.array([.5,.1,.3])
        rotation = Rotation.from_euler('x',60,degrees=True).as_matrix()
        raw = dict(scene=dict(table=dict(type='plane', pose=[0,0,.13,1,0,0,0])))
        obs = observation(target,raw,origin,rotation,.2,np.random.default_rng(42))
        table = obs['scene_points'][obs['scene_mask']==0] @ rotation.T + origin
        self.assertEqual(table.shape,(1536,3))
        np.testing.assert_allclose(table[:,2],.13, atol=1e-6)
