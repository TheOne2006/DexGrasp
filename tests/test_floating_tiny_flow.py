"""Pose-only likelihood regression for repeated A1 blocks in frozen evaluation."""
import copy
from dataclasses import replace
import unittest

import torch

from DexGrasp.inference.floating_tiny import FloatingTinyFlow
from DexGrasp.inference.likelihood import integrate
from DexGrasp.models.keypoint_flow.model import KeypointModel


class FloatingTinyTests(unittest.TestCase):
    def test_repeated_bias_keeps_each_pose_gradient(self):
        from helpers import FixtureEncoder, condition, small_config

        torch.manual_seed(42)
        cfg = replace(small_config(), depth=4, stages=3, variant='object_only',
                      self_attention_backend='centered_fp32', geometry_source='grasp',
                      repeat_middle_pair=True, core_repeats=3)
        model = KeypointModel(cfg, encoder_factory=FixtureEncoder).eval().requires_grad_(False)
        batch = condition()
        batch['h32'] = batch.pop('palm_gap')
        initial = torch.randn(2, *cfg.state_shape)
        probe = torch.randint(2, initial.shape).float() * 2 - 1
        with torch.autocast('cpu', dtype=torch.bfloat16):
            with torch.no_grad():
                context = model.encode(batch, cache_kv=True)
            expected = integrate(lambda x, t: model(x, t, context), initial, probe, 20)
            flow = FloatingTinyFlow(copy.deepcopy(model), graph=False)
            actual = flow.integrate(context, initial, probe)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         'requires CUDA BF16')
    def test_fused_rounding_and_input_gradients(self):
        from DexGrasp.inference._frozen_affine import Affine, GatedResidual

        generator = torch.Generator(device='cuda').manual_seed(42)
        x = torch.randn(4, 63, 512, device='cuda', generator=generator, requires_grad=True)
        params = torch.randn(4, 1536, device='cuda', dtype=torch.bfloat16, generator=generator)
        gamma, beta, gate = params.chunk(3, -1)
        update = torch.randn(x.shape, device='cuda', dtype=torch.bfloat16,
                             generator=generator, requires_grad=True)
        probe = torch.randn(x.shape, device='cuda', generator=generator)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            affine = (1 + gamma[:, None]) * x + beta[:, None]
            skip = x + gate[:, None] * update
            pairs = [(Affine.apply(x, gamma, beta), affine, (x,)),
                     (GatedResidual.apply(x, gate[:, None], update), skip, (x, update))]
            for actual, reference, args in pairs:
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                expected = torch.autograd.grad(reference, args, grad_outputs=probe)
                observed = torch.autograd.grad(actual, args, grad_outputs=probe)
                for a, b in zip(observed, expected, strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
