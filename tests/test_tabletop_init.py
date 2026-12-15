"""Tabletop transfer and optional pure-environment inputs. No optimizer updates."""
from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest

import torch

from DexGrasp.inference.predict import predict
from DexGrasp.models.keypoint_flow.config import ModelConfig
from DexGrasp.models.keypoint_flow.model import KeypointModel
from DexGrasp.models.keypoint_flow.tabletop import initialize_tabletop
from DexGrasp.train.initialization import initialize_checkpoint
from helpers import FixtureEncoder


class JointFixture(FixtureEncoder):
    def forward(self, points, mask, *, scene_points=None, scene_mask=None, scene_indices=None):
        obj, centers = super().forward(points, mask)
        if scene_points is None:
            return obj, centers
        env, positions = super().forward(scene_points, scene_mask)
        return torch.cat((obj, env), 1), torch.cat((centers, positions), 1)


class TabletopInitTests(unittest.TestCase):
    def setUp(self):
        recipe = Path(__file__).resolve().parents[1] / 'config/models/loop/Tabletop_J2_1024.json'
        cfg = replace(ModelConfig.from_file(recipe, hand_reference_length_m=.2),
                      width=32, heads=4, backbone_channels=16, tokens=8)
        parent = replace(cfg, scene_conditioning=False, shared_scene_backbone=False,
                         alternate_scene_attention=False, optional_environment=False)
        self.floating = KeypointModel(parent, encoder_factory=JointFixture).eval()
        self.target = KeypointModel(cfg, encoder_factory=JointFixture).eval()
        initialize_tabletop(self.target, self.floating)

    def test_inheritance_zero_residual_and_gradients(self):
        model = self.target
        self.assertEqual([len(model.blocks[i].cross) for i in model.cfg.block_order], [1, 2]*6)
        raw = dict(object_points=torch.randn(4, 1024, 3), grasp_direction_cmd=torch.randn(4, 3),
                   h32=torch.rand(4, 1), grasp_condition_mode=torch.arange(4))
        x = torch.randn(4, 3, 21, 3)
        t = torch.rand(4)
        ref = self.floating(x, t, self.floating.encode(raw))
        off = model(x, t, model.encode(raw))
        on = model(x, t, model.encode(dict(raw, scene_points=torch.randn_like(raw['object_points']))))
        self.assertTrue(torch.equal(off, ref) and torch.equal(on, ref))
        on.square().mean().backward()
        for block in model.blocks[1::2]:
            self.assertGreater(block.cross[1].output.weight.grad.norm().item(), 0.)
            self.assertTrue(torch.equal(block.cross[0].query.weight, block.cross[1].query.weight))
            self.assertNotEqual(block.cross[0].query.weight.data_ptr(), block.cross[1].query.weight.data_ptr())
        with torch.no_grad():
            for block in model.blocks[1::2]:
                block.cross[1].output.bias.fill_(1.)
        self.assertTrue(torch.equal(model(x, t, model.encode(raw)), ref))
        points = dict(object_points=raw['object_points'])
        self.assertTrue(torch.equal(predict(model, points, noise=x, steps=2),
                                    predict(self.floating, points, noise=x, steps=2)))
        with self.assertRaises(ValueError):
            model.encode(dict(points, scene_points=torch.zeros(4, 2048, 3)))
        with self.assertRaises(ValueError):
            model.encode(dict(points, scene_mask=torch.zeros(4, 1024)))

    def test_only_explicit_pretrained_transfer_can_start_at_zero(self):
        model = self.target
        identity = dict(hand_urdf_sha256='urdf')
        state = dict(model_config=asdict(model.cfg), method='fm', step=0, schema=model.cfg.checkpoint_schema,
                     model=model.state_dict(), hand_spec_sha256='hand', data_identity=identity)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'init.pt'
            torch.save(state, path)
            with self.assertRaises(ValueError):
                initialize_checkpoint(model, path, identity, 'hand', pretrained=True)
            state['transfer'] = dict(kind='floating_to_tabletop', source_step=70000, source_sha256='source')
            torch.save(state, path)
            initialize_checkpoint(model, path, identity, 'hand', pretrained=True)
            with self.assertRaises(ValueError):
                initialize_checkpoint(model, path, identity, 'other', pretrained=True)
            with self.assertRaises(ValueError):
                initialize_checkpoint(model, path, identity, 'hand')
