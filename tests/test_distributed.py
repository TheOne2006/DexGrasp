"""DDP data/forward regression tests. No optimizer steps are performed."""
import unittest
from unittest.mock import patch
import torch
from DexGrasp.train.batches import GlobalBatchStream, cached_batch, StreamBatchSampler
from DexGrasp.train.distributed import FMLossModule, local_device_index
from DexGrasp.models.keypoint_flow.model import KeypointModel
from DexGrasp.models.shared.geometry_encoder import farthest_point_indices
from helpers import FixtureEncoder, small_config, condition


class CachedFixtureEncoder(FixtureEncoder):
    def forward(self, points, mask, *, indices=None):
        if indices is None:
            indices = farthest_point_indices(points, self.tokens)
        rows = torch.arange(len(points))[:, None]
        features = self.project(torch.cat((points, mask[..., None].float()), -1))
        return features[rows, indices], points[rows, indices]


class DistributedTests(unittest.TestCase):
    def test_resize_preserves_sample_positions_across_epochs_and_restart(self):
        # The old two-update segment consumed 16 positions. Two new microbatches
        # per update now consume 24 positions, crossing several epoch boundaries.
        reference = GlobalBatchStream(13, 1, 1, 0, 19)
        for consumed in (16, 40):
            ranks = [GlobalBatchStream(13, 3, 4, rank, 19, start_sample=consumed) for rank in range(4)]
            joined = [row for micro in range(2) for stream in ranks for row in stream.indices(micro)]
            self.assertEqual(joined, [reference.indices(i)[0] for i in range(consumed, consumed+24)])

    def test_arbitrary_world_size_and_accumulation_prefetch_resume(self):
        for world in (1, 2, 4, 8):
            for size in (7, 113):
                streams = [GlobalBatchStream(size, 3, world, rank, 19) for rank in range(world)]
                serial = GlobalBatchStream(size, 3*world, 1, 0, 19)
                for micro in range(12):
                    self.assertEqual(sum((s.indices(micro) for s in streams), []), serial.indices(micro))
                for rank in range(world):
                    fresh = GlobalBatchStream(size, 3, world, rank, 19)
                    all_batches = list(StreamBatchSampler(fresh, 0, 12))
                    resumed = GlobalBatchStream(size, 3, world, rank, 19)
                    self.assertEqual(list(StreamBatchSampler(resumed, 6, 12)), all_batches[6:])

    def test_device_mapping_supports_isolated_and_standard_launch(self):
        with patch.dict('os.environ', {'LOCAL_RANK': '3'}, clear=True):
            self.assertEqual(local_device_index(), 3)
        with patch.dict('os.environ', {'LOCAL_RANK': '3', 'DEXGRASP_ISOLATED_GPU': '1'}, clear=True):
            self.assertEqual(local_device_index(), 0)

    def test_full_2048_batch_is_partition_of_common_stream_and_resumes(self):
        serial = GlobalBatchStream(800, 2048, 1, 0, 42)
        ranks = [GlobalBatchStream(800, 256, 8, r, 42) for r in range(8)]
        for step in range(6):
            shards = [s.indices(step) for s in ranks]
            self.assertTrue(all(len(s) == 256 for s in shards))
            joined = sum(shards, [])
            self.assertEqual(joined, serial.indices(step))
            self.assertTrue(all(0 <= i < 800 for i in joined))
            self.assertEqual(GlobalBatchStream(800, 256, 8, 5, 42).indices(step), shards[5])
        first = serial.indices(0)
        self.assertEqual(sorted(first[:800]), list(range(800)))
        self.assertEqual(sorted(first[800:1600]), list(range(800)))
        self.assertGreater(len(first), len(set(first)))

    def test_cache_gather_keeps_condition_target_pairing_and_repeated_indices(self):
        cache = dict(condition={'x': torch.arange(30).reshape(10, 3)}, keypoints_gt=torch.arange(10))
        indices = [7, 2, 7, 0]
        batch = cached_batch(cache, indices)
        torch.testing.assert_close(batch['condition']['x'], cache['condition']['x'][indices])
        torch.testing.assert_close(batch['keypoints_gt'], torch.tensor(indices))

    def test_cached_fps_keeps_forward_and_gradients(self):
        torch.manual_seed(9)
        model = KeypointModel(small_config(), encoder_factory=CachedFixtureEncoder)
        c = condition(); state = torch.randn(2, 21, 3); t = torch.tensor([.1, .7])
        expected = model(state, t, model.encode(c)); expected.square().mean().backward()
        grads = {k: p.grad.clone() for k, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        cached = {**c, 'object_fps_indices': farthest_point_indices(c['object_points'], model.cfg.tokens),
                  'scene_fps_indices': farthest_point_indices(c['scene_points'], model.cfg.tokens)}
        actual = model(state, t, model.encode(cached)); actual.square().mean().backward()
        torch.testing.assert_close(actual, expected)
        for key, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad, grads[key])

    def test_loss_wrapper_includes_encoder_gradients(self):
        model = KeypointModel(small_config(), encoder_factory=FixtureEncoder)
        loss = FMLossModule(model)(dict(condition=condition(), keypoints_gt=torch.randn(2, 21, 3)))
        loss.backward()
        self.assertTrue(model.object_encoder.project.weight.grad.abs().sum() > 0)
        self.assertTrue(model.scene_encoder.project.weight.grad.abs().sum() > 0)


if __name__ == '__main__':
    unittest.main()
