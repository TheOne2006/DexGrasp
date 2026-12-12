"""Sampling and optional-condition regression for three-frame floating FM."""
import copy
from dataclasses import replace
import unittest

import torch

from DexGrasp.inference.floating_tiny import FloatingTinyFlow
from DexGrasp.inference.likelihood import integrate
from DexGrasp.models.keypoint_flow.model import KeypointModel
from DexGrasp.train.objectives import draw_grasp_modes
from helpers import FixtureEncoder, condition, small_config


class UniformGraspModesTests(unittest.TestCase):
    def test_per_sample_sampling_and_reproducibility(self):
        reference = torch.empty(100_000)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            state = torch.get_rng_state()
            uniform = draw_grasp_modes(reference, 'uniform')
            torch.set_rng_state(state)
            self.assertTrue(torch.equal(uniform, draw_grasp_modes(reference, 'uniform')))
            self.assertEqual(uniform.shape, reference.shape)
            self.assertEqual(uniform.dtype, torch.long)
            fractions = uniform.bincount().float() / len(reference)
            torch.testing.assert_close(fractions, torch.full((4,), .25), atol=.01, rtol=0)
            legacy = draw_grasp_modes(reference).bincount().float() / len(reference)
            torch.testing.assert_close(legacy, torch.tensor([.5, 1/6, 1/6, 1/6]), atol=.01, rtol=0)
            with self.assertRaises(ValueError):
                draw_grasp_modes(reference, 'bogus')

    def test_masked_inputs_and_pose_vjp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            cfg = replace(small_config(), depth=4, stages=3, variant='object_only',
                          self_attention_backend='centered_fp32', geometry_source='grasp',
                          repeat_middle_pair=True, core_repeats=3, optional_grasp_conditions=True)
            model = KeypointModel(cfg, encoder_factory=FixtureEncoder).eval().requires_grad_(False)
            batch = condition(batch=4)
            batch['h32'] = batch.pop('palm_gap')
            batch['grasp_condition_mode'] = torch.arange(4)
            x = torch.randn(4, *cfg.state_shape)
            probe = torch.randint(2, x.shape).float()*2 - 1
            changed = dict(batch, grasp_direction_cmd=batch['grasp_direction_cmd'].clone(), h32=batch['h32'].clone())
            changed['grasp_direction_cmd'][[0, 2]] = torch.tensor([1., 0., 0.])
            changed['h32'][[0, 1]] += .05
            with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
                ctx = model.encode(batch, cache_kv=True)
                other = model.encode(changed, cache_kv=True)
                t = torch.full((4,), .5)
                torch.testing.assert_close(model(x, t, ctx), model(x, t, other), rtol=0, atol=0)
                for mode in (0, 1):
                    supplied = {'object_points': batch['object_points']}
                    if mode:
                        supplied['grasp_direction_cmd'] = batch['grasp_direction_cmd']
                    bare = model.encode(supplied, cache_kv=True)
                    torch.testing.assert_close(model(x, t, bare)[mode], model(x, t, ctx)[mode])
                expected = integrate(lambda z, time: model(z, time, ctx), x, probe, 20)
                actual = FloatingTinyFlow(copy.deepcopy(model), graph=False).integrate(ctx, x, probe)
                for a, b in zip(actual, expected, strict=True):
                    torch.testing.assert_close(a, b)
