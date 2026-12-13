import unittest
import torch
from DexGrasp.train.tabletop_checks import missing_gradients, validate_cursor, validate_adamw


class TabletopChecks(unittest.TestCase):
    def test_cursor(self):
        saved = dict(world_size=4, global_batch_size=2816, samples_consumed=56320,
                     sampler='global-epoch-stream-v1', sync_batchnorm=True, rank_rng=[{}]*4)
        validate_cursor(saved, 20, 4, 2816)
        for field in saved:
            with self.subTest(field), self.assertRaises(ValueError):
                validate_cursor({k:v for k,v in saved.items() if k != field}, 20, 4, 2816)

    def test_gradient_and_optimizer_coverage(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        model.weight.grad = torch.ones_like(model.weight)
        self.assertEqual(missing_gradients(model), ['bias'])
        model.bias.grad = torch.ones_like(model.bias)
        self.assertEqual(missing_gradients(model), [])
        with self.assertRaises(RuntimeError):
            validate_adamw(model, optimizer, 1)
        for p in model.parameters():
            optimizer.state[p]['step'] = torch.tensor(1.)
        self.assertEqual(validate_adamw(model, optimizer, 1), 2)
        with self.assertRaises(RuntimeError):
            validate_adamw(model, optimizer, 2)
