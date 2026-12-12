"""AL3 release checks. No optimizer updates or training data required."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from DexGrasp.models.backends import deferred_sparse_bn
from DexGrasp.train.config import load_config
from DexGrasp.train.schedule import learning_rate
from DexGrasp.train.update_audit import UpdateAudit


RECIPE = Path(__file__).resolve().parents[1] / 'config/train/formal/Final_floating.json'


class AL3RecipeTests(unittest.TestCase):
    def test_release_matches_profile_and_checkpoint_schedule(self):
        cfg = load_config(RECIPE)
        self.assertEqual(cfg, load_config(RECIPE, execution_profile='AL3'))
        self.assertEqual(Path(cfg['dataset_root']).name, 's12-adaptive')
        self.assertTrue(cfg['model']['conditioning']['depth'])
        self.assertEqual(cfg['model']['stages'], 3)
        self.assertEqual((cfg['batch_size'], cfg['accumulation'], cfg['seed']), (1200, 1, 42))
        self.assertEqual((cfg['max_steps'], cfg['lr_horizon_steps'], cfg['save_every']), (200000, 300000, 5000))
        self.assertAlmostEqual(learning_rate(cfg, 199999, cfg['lr']), 6.639126009095879e-5, places=15)
        for name, blocks in [('raw', 8), ('J2', 5)]:
            reference = load_config(RECIPE, execution_profile=name)
            self.assertEqual(reference['model'], cfg['model'])
            self.assertEqual(reference['checkpoint_transformer_blocks'], blocks)
            self.assertFalse(reference.get('block_scaled_linear'))
            self.assertNotIn('sparse_decoder_output_range', reference)

    def test_reject_incompatible_settings(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'config.json'
            for key, value in [('deferred_sparse_bn', False), ('lr_horizon_steps', 199999),
                               ('projection_recipe', 'unknown'), ('all_rank_update_audit', 'false')]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    path.write_text(json.dumps({**json.loads(RECIPE.read_text()), key: value}))
                    load_config(path)

    def test_scaled_sparse_norm_restores_running_statistics(self):
        norm = torch.nn.SyncBatchNorm(2, momentum=1.)
        norm.preactivation_scale = 16.
        values = torch.tensor([[1., 100.], [2., 50.], [3., -10.]])
        y = deferred_sparse_bn.normalize(norm, values / 16)
        torch.testing.assert_close(y, torch.nn.functional.batch_norm(values, None, None, training=True))
        plan = deferred_sparse_bn.RunningStatsPlan([norm])
        with patch.object(deferred_sparse_bn.dist, 'all_reduce') as reduce:
            flight = deferred_sparse_bn.begin([norm], plan)
            deferred_sparse_bn.finish([norm], flight, plan)
            reduce.return_value.wait.assert_called_once()
        torch.testing.assert_close(norm.running_mean, values.mean(0))
        torch.testing.assert_close(norm.running_var, values.var(0))
        self.assertEqual(int(norm.num_batches_tracked), 1)

    def test_resume_audit_rejects_skipped_update(self):
        with tempfile.TemporaryDirectory() as root:
            counter = torch.tensor(101.)
            optimizer = SimpleNamespace(state={0: {'step': counter}})
            audit = UpdateAudit(Path(root), 0, 100, 10, 'cpu')
            try:
                audit.record(0, optimizer, torch.tensor(1.), torch.tensor(.1))
                counter.fill_(102)
                audit.record(1, optimizer, torch.tensor(2.), torch.tensor(.2))
                self.assertEqual(audit.publish(2, 102, optimizer)['grad_norm_peak_step'], 102)
                audit.record(0, optimizer, torch.tensor(1.), torch.tensor(.1))
                with self.assertRaises(FloatingPointError):
                    audit.publish(1, 103, optimizer)
            finally:
                audit.close()
            report = json.loads((Path(root) / 'numerical_failure.json').read_text())
            self.assertEqual(report['skipped_updates'], [103])


@unittest.skipUnless(os.environ.get('DEXGRASP_GPU_TESTS') == '1' and torch.cuda.is_available()
                     and torch.cuda.get_device_capability() == (12, 0), 'requires an SM120 GPU')
class AL3KernelTests(unittest.TestCase):
    def test_compact_cross_matches_repeated_bias(self):
        from DexGrasp.models.backends.compact_cross import attention
        torch.manual_seed(42)
        inputs = [torch.randn(2, 8, n, d, device='cuda', dtype=torch.bfloat16, requires_grad=True)
                  for n, d in [(63, 64), (128, 64), (128, 64), (21, 128)]]
        q, k, v, bias = inputs
        out = attention(*inputs)[0]
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias.repeat(1, 1, 3, 1))
        dy = torch.randn_like(out)
        for actual, expected in zip((out, *torch.autograd.grad(out, inputs, dy)),
                                    (ref, *torch.autograd.grad(ref, inputs, dy))):
            self.assertLess((actual.float()-expected.float()).norm(), .02*expected.float().norm())

    def test_split_weight_gradient_matches_unsplit(self):
        from DexGrasp.models.backends.block_scaled_linear import linear
        torch.manual_seed(42)
        inputs = [torch.randn(*shape, device='cuda', dtype=torch.bfloat16, requires_grad=True)
                  for shape in [(1200, 63, 512), (512, 512), (512,)]]
        dy = torch.randn_like(inputs[0])
        def gradient(split):
            out = linear(*inputs, 'nvfp4_row_adaptive', split)
            return torch.autograd.grad(out, inputs, dy)[1].float()
        actual, expected = gradient(True), gradient(False)
        self.assertLess((actual-expected).norm(), .01*expected.norm())
