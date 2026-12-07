"""The native generation adapter must share the corrected physical verdict."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
from DexGrasp.envs.tabletop.batcher import TabletopSlideFCBatcher
from DexGrasp.envs.tabletop.protocol import _evaluate
from tests.envs.test_tabletop_contacts import Scene


class GenerationContactGate(unittest.TestCase):
    def test_initial_collision_cannot_publish_a_successful_grasp(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = OmegaConf.create(dict(hand=dict(xml_path='fixture'), op=dict(noslip_iterations=0),
                                        tabletop_output=folder))
            factory = SimpleNamespace(stats={}, release_execution=lambda: None)
            def replay(entries, hosts, indices, **kwargs):
                return _evaluate(entries, hosts, indices, backend='cpu',
                                 slide_checkpoint_path=kwargs['slide_checkpoint_path'])
            fake_warp = SimpleNamespace(WarpFactory=lambda *args, **kwargs: factory)
            with patch('DexGrasp.envs.tabletop.batcher.make_host', return_value=Scene()), \
                 patch('DexGrasp.envs.tabletop.batcher.evaluate', side_effect=replay), \
                 patch.dict(sys.modules, {'DexGrasp.envs.tabletop.warp': fake_warp}):
                batcher = TabletopSlideFCBatcher(cfg, scene_paths=[root/'scene'])
                q = np.array([[.3, 0., .019, 1., 0., 0., 0.]])
                candidate = dict(scene_path=str(root/'scene'), pregrasp_qpos=q, grasp_qpos=q, squeeze_qpos=q)
                batcher.push([candidate], ['original-candidate'])
                row = batcher.flush()['results'][0]
            self.assertEqual(row['source_name'], 'original-candidate')
            self.assertFalse(row['success'])
            self.assertIsNone(row['output_data'])
            self.assertEqual(row['metrics']['protocol'], 'tabletop-slide-fc/v3')
            self.assertEqual(row['metrics']['slide']['simulation_steps'], 0)
            self.assertEqual(row['metrics']['directions'], [])
            report = np.load(row['metrics']['artifact'], allow_pickle=True).item()
            self.assertEqual(report['counts']['input'], 1)
            checkpoint = next((root/'slide-checkpoints-v3').glob('*.npy'))
            saved = np.load(checkpoint, allow_pickle=True).item()
            self.assertEqual(saved['identity']['policy']['contact_rule'], 'all-stages-liftoff-recontact/v3')
