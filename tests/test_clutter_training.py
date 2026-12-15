"""Check scene isolation, gradients, LR groups and cursor recovery without stepping AdamW."""
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
import torch

from DexGrasp.models.keypoint_flow.model import KeypointModel
from DexGrasp.models.keypoint_flow.config import ModelConfig
from DexGrasp.train.optimizers import make_optimizer
from DexGrasp.train.schedule import apply_learning_rate
from DexGrasp.data.clutter_cache import ClutterTrainingDataset
from helpers import FixtureEncoder


class SyntheticEncoder(FixtureEncoder):
    def encode_voxels(self, raw):
        return raw['voxel_features'], raw['token_centers']


class ClutterTrainingTests(unittest.TestCase):
    def setUp(self):
        recipe = Path(__file__).resolve().parents[1]/'config/models/loop/Tabletop_J2_1024.json'
        cfg = replace(ModelConfig.from_file(recipe, hand_reference_length_m=.2),
                      width=32, heads=4, backbone_channels=16, tokens=8)
        self.model = KeypointModel(cfg, encoder_factory=SyntheticEncoder)
        self.batch = dict(token_centers=torch.randn(8,16,3), voxel_features=torch.randn(8,16,32),
                          voxel_coordinates=torch.empty(0),token_voxel_rows=torch.empty(0),
                          scene_visible=torch.arange(8)>=4,grasp_condition_mode=torch.arange(8)%4,
                          h32=torch.rand(8,1)*.05,grasp_direction_cmd=torch.randn(8,3))

    def test_mixed_vs_separate(self):
        m = self.model
        x,t = torch.randn(8,3,21,3),torch.rand(8)
        for checkpoint in (0,5):
            m.checkpoint_transformer_blocks = checkpoint
            m.reuse_block_condition = 'kv_bias'
            m.zero_grad(set_to_none=True)
            actual = m(x,t,m.encode(self.batch))
            raw = {k:v for k,v in self.batch.items() if k!='scene_visible'}
            both = m(x,t,m.encode(raw))
            for k in ('token_centers','voxel_features'):
                raw[k] = raw[k][:,:8]
            solo = m(x,t,m.encode(raw))
            self.assertTrue(torch.equal(actual[:4],solo[:4]))
            self.assertTrue(torch.equal(actual[4:],both[4:]))
            self.assertFalse(torch.equal(actual[:4],both[:4]))
            actual[:4].square().mean().backward()
            for block in m.blocks[1::2]:
                self.assertEqual(block.cross[1].output.weight.grad.abs().max().item(),0.)

    def test_new_parameters_only_get_scene_lr(self):
        cfg = dict(optimizer='adamw',lr=2e-5,scene_lr=1.2e-4,weight_decay=0.,
                   lr_schedule='warmup_cosine',warmup_steps=1000,warmup_start_factor=.1,
                   lr_min=2e-6,max_steps=100000)
        opt = make_optimizer(self.model,cfg)
        ids = [{id(p) for p in g['params']} for g in opt.param_groups]
        self.assertFalse(ids[0] & ids[1])
        self.assertEqual(ids[0]|ids[1],{id(p) for p in self.model.parameters()})
        for block in self.model.blocks[1::2]:
            self.assertIn(id(block.cross[1].output.weight),ids[1])
            self.assertIn(id(block.modulations[2][1].weight),ids[1])
            self.assertIn(id(block.modulations[3][1].weight),ids[0])
        for step,ratio in [(0,.1),(1000,1),(100000,.1)]:
            values=apply_learning_rate(opt,cfg,step)
            for branch,key in [('adamw','lr'),('scene','scene_lr')]:
                self.assertAlmostEqual(values[branch],ratio*cfg[key],places=14)

    def test_mask_resume(self):
        def stream(cursor):
            dataset=ClutterTrainingDataset.__new__(ClutterTrainingDataset)
            dataset.cursor=cursor
            dataset.drop=.2
            dataset.seed=42
            dataset.stride=8*720
            dataset.batch=lambda x,visible:visible
            return dataset
        a=stream(0)
        first=a.__getitems__(range(720))
        second=a.__getitems__(range(720))
        self.assertEqual(first.sum(),576)
        self.assertFalse(np.array_equal(first,second))
        self.assertTrue(np.array_equal(second,stream(8*720).__getitems__(range(720))))


class TrainingLogTests(unittest.TestCase):
    def test_restore_and_resume(self):
        from tempfile import TemporaryDirectory
        from DexGrasp.train.update_audit import VerifiedLog
        with TemporaryDirectory() as dst:
            p = Path(dst)/'audit.jsonl'
            log = VerifiedLog(p)
            log.write('first\n')
            log.write('second\n')
            log.flush()
            p.write_bytes(b'first\n')
            log.verify()
            log.write('third\n')
            log.close()
            other = VerifiedLog(p)
            other.write('fourth\n')
            other.verify()
            other.close()
            self.assertEqual(p.read_bytes(),b'first\nsecond\nthird\nfourth\n')
