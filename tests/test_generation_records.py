"""Publishing and resuming must preserve a fixed set of candidate identities."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dexgrasp.data.generation.capacity import group_fits, stage_limits
from dexgrasp.data.generation.records import atomic_json, read_scene, scene_path
from dexgrasp.data.generation.run import generate
from dexgrasp.data.generation.sampling import samples
from dexgrasp.data.generation.select import select


class GenerationRecordsTest(unittest.TestCase):
    def setUp(self):
        self.scene = dict(dataset='dgn5k',object_id='cup',scale_code='008')
        self.sampling = dict(seed=42,directions_per_scene=3,samples_per_direction=1,
                             directions='uniform_sphere')

    def test_target_ids_and_seeds_do_not_follow_device(self):
        attempts = list(samples(self.scene,self.sampling))
        other = list(samples(dict(self.scene,dataset='objaverse'),self.sampling))
        larger = list(samples(self.scene,dict(self.sampling,directions_per_scene=5)))
        self.assertEqual(attempts,larger[:3])
        self.assertEqual(len({r['id'] for r in attempts+other}),6)
        self.assertEqual(len({r['noise_seed'] for r in attempts+other}),6)

    def test_atomic_scene_and_resume(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)/'run'
            cfg = dict(sampling=self.sampling, execution={},output={'directory':str(root)})
            def worker(config, scenes, recipe, output, identity):
                rows = list(samples(self.scene,self.sampling))
                for row, score in zip(rows,[9.,11.,None]):
                    row['eval'] = dict(score=score)
                atomic_json(scene_path(root,self.scene),dict(**self.scene,run_identity=identity,candidates=rows))
            with patch('dexgrasp.data.generation.run.load_config', return_value=(cfg,[self.scene],{})), \
                 patch('dexgrasp.data.generation.run.package_identity', return_value='test-implementation'), \
                 patch('dexgrasp.data.generation.run.launch_workers', side_effect=worker) as launch:
                generate('example')
                self.assertTrue(generate('example')['resumed'])
                self.assertEqual(launch.call_count,1)
            selected = Path(temp)/'selected.jsonl'
            self.assertEqual(select(root, selected, top=1)['selected'],1)
            self.assertEqual(json.loads(selected.read_text())['score'],11.)
            original = read_scene(root,self.scene)
            with self.assertRaises(ValueError):
                atomic_json(scene_path(root,self.scene),{'x':float('nan')})
            self.assertEqual(read_scene(root,self.scene),original)

    def test_bank_geometry_and_physical_capacity_are_independent(self):
        self.assertTrue(group_fits([(20,3)],(30,4),{'mesh_source_bytes':100,'geom_slots_times_scenes':8}))
        self.assertFalse(group_fits([(20,3)],(30,5),{'mesh_source_bytes':100,'geom_slots_times_scenes':8}))
        execution = dict(batch_size=dict(refine_candidates_max=640,eval_direction_worlds_max=4096),
                         memory_profile=dict(reserve_mib=1024, refine_mib_per_candidate=10,eval_mib_per_world=5))
        self.assertEqual(stage_limits(execution, 2024*1024**2),
                         dict(refine_candidates_max=100,eval_direction_worlds_max=200))
