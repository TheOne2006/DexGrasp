"""Optional GPU kernel equivalence checks; no optimizer updates."""
import copy
import os
import unittest
from dataclasses import replace
import torch
from DexGrasp.train.config import DEFAULT_RUN
from DexGrasp.models.shared.geometry_encoder import farthest_point_indices
from DexGrasp.models.shared.transformer import ConditionalBlock
from DexGrasp.models.keypoint_flow.model import KeypointModel
from DexGrasp.models.registry import configure_execution
from helpers import condition, small_config, FixtureEncoder


class RematerializedTransformerTests(unittest.TestCase):
    def check_model(self, device):
        torch.manual_seed(71)
        settings = replace(small_config(), variant=None, stages=3, geometry_source='grasp',
                           self_attention_backend='centered_fp32',
                           conditioning=dict(geometry_bias=True, depth=True, direction_adaln=True))
        gold = KeypointModel(settings, encoder_factory=FixtureEncoder).to(device)
        standard, recomputed = copy.deepcopy(gold), copy.deepcopy(gold)
        execution = dict(DEFAULT_RUN, checkpoint_direction_bias=True, compile_transformer=device == 'cuda')
        configure_execution(standard, execution)
        configure_execution(recomputed, dict(execution, checkpoint_transformer_blocks=settings.depth))
        inputs = condition(device=device)
        inputs['h32'] = inputs['palm_gap']
        state = torch.randn(2, 3, 21, 3, device=device)
        time = torch.tensor([.2, .6], device=device)
        def evaluate(model, mixed):
            with torch.autocast(device, enabled=mixed, dtype=torch.bfloat16):
                output = model(state, time, model.encode(inputs))
            output.float().square().mean().backward()
            groups = {}
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                groups.setdefault(name.split('.')[0], []).append(parameter.grad.detach().float().flatten())
            return dict(output=output.detach().float(), **{k: torch.cat(v) for k,v in groups.items()})
        fp32 = evaluate(gold, False)
        ordinary = evaluate(standard, device == 'cuda')
        actual = evaluate(recomputed, device == 'cuda')
        for key in fp32:
            if device == 'cpu':
                torch.testing.assert_close(actual[key], ordinary[key], atol=1e-7, rtol=1e-5, msg=key)
            else:
                # Apply the existing two-percent BF16 norm error budget to both paths and
                # compare their outputs and gradients, including the shared encoder.
                bound = .02*fp32[key].norm().item()+1e-6
                for left, right in ((ordinary, fp32), (actual, fp32), (actual, ordinary)):
                    self.assertLessEqual((left[key]-right[key]).norm().item(), bound, key)

    def test_cpu_preserves_outputs_and_gradients(self):
        self.check_model('cpu')

    @unittest.skipUnless(os.environ.get('DEXGRASP_GPU_TESTS') == '1' and torch.cuda.is_available(),
                         'explicit GPU checks required')
    def test_compiled_bf16_against_fp32(self):
        # Other tests compile different model shapes in this same interpreter.
        torch.compiler.reset()
        self.addCleanup(torch.compiler.reset)
        self.check_model('cuda')


@unittest.skipUnless(os.environ.get('DEXGRASP_GPU_TESTS') == '1' and torch.cuda.is_available(),
                     'explicit DEXGRASP_GPU_TESTS=1 required')
class ExecutionTests(unittest.TestCase):
    def test_shared_scene_backbone_preserves_fps_groups_and_alternating_cross_attention(self):
        from DexGrasp.models.keypoint_flow.config import ModelConfig
        from pathlib import Path
        recipe = Path(__file__).resolve().parents[1]/'config/models/loop/Final_tabletop.json'
        cfg = replace(ModelConfig.from_file(recipe, hand_reference_length_m=.2),
                      width=32, heads=4, tokens=8, backbone_channels=16)
        model = KeypointModel(cfg).cuda().eval()
        raw = condition(batch=1, device='cuda')
        raw['h32'] = raw['palm_gap']
        model.cache_condition_indices(raw)
        calls = []
        handle = model.object_encoder.backbone.register_forward_hook(lambda *_: calls.append(1))
        self.addCleanup(handle.remove)
        state = torch.randn(1, *cfg.state_shape, device='cuda')
        time = torch.full((1,), .5, device='cuda')
        with torch.no_grad():
            context = model.encode(raw, cache_kv=True)
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(model.feature_encoders()), 1)
            for i, prefix in enumerate(('object', 'scene')):
                torch.testing.assert_close(context.centers[i][0],
                    raw[prefix+'_points'][0, raw[prefix+'_fps_indices'][0]], rtol=0, atol=0)
            self.assertEqual([len(context.kv[i]) for i in cfg.block_order], [1, 2]*6)
            cached = model(state, time, context)
            context.kv = None
            torch.testing.assert_close(model(state, time, context), cached)

    def test_cached_voxels_join_repeated_observations_and_average_mixed_masks(self):
        import numpy as np
        from DexGrasp.data.observation_geometry import ObservationGeometry
        cfg = replace(small_config(), tokens=8, variant='full')
        obj = np.full((2, 1024, 3), -0.01, dtype=np.float32)
        scene = np.zeros((2, 2048, 3), dtype=np.float32)
        scene[:, :1024] = obj
        scene[1, 1024:] = 0.15
        mask = np.zeros((2, 2048), dtype=np.float32)
        mask[:, :512] = 1
        geometry = ObservationGeometry(dict(object_points=obj, scene_points=scene, scene_mask=mask),
            cfg, mode='voxels', device=torch.device('cuda'), fps_backend='triton')
        batch = geometry.batch(np.array([1, 0, 1]))
        coords = batch['voxel_coordinates']
        for i in range(3):
            mixed = (coords[:, 0] == i) & (coords[:, 1] < 0)
            self.assertEqual(mixed.sum().item(), 1)
            self.assertEqual(batch['voxel_features'][mixed].item(), 0.75)
        selected = coords[batch['token_voxel_rows']]
        torch.testing.assert_close(selected[..., 0], torch.arange(3)[:, None].expand_as(selected[..., 0]).int())
        expected = torch.floor(batch['token_centers'] / (cfg.voxel_size_m / cfg.coord_scale_m)).int()
        torch.testing.assert_close(selected[..., 1:], expected)
        torch.testing.assert_close(batch['token_centers'][0], batch['token_centers'][2])

    def test_selected_sparse_gather_matches_slice_forward_and_backward(self):
        import MinkowskiEngine as ME
        from DexGrasp.models.shared.geometry_encoder import selected_point_features
        torch.manual_seed(42)
        points = torch.randn(2, 1024, 3, device='cuda')*4
        coordinates = torch.cat((torch.arange(2, device='cuda').repeat_interleave(1024)[:, None],
                                 points.reshape(-1, 3)), -1)
        field = ME.TensorField(features=torch.randn(2048, 7, device='cuda'), coordinates=coordinates,
                               quantization_mode=ME.SparseTensorQuantizationMode.UNWEIGHTED_AVERAGE)
        sparse = field.sparse()
        features = sparse.F.detach().requires_grad_(True)
        output = ME.SparseTensor(features=features, coordinate_map_key=sparse.coordinate_map_key,
                                 coordinate_manager=sparse.coordinate_manager)
        indices = farthest_point_indices(points, 128)
        rows = torch.arange(2, device='cuda')[:, None]
        expected = output.slice(field).F.reshape(2, 1024, -1)[rows, indices]
        actual = selected_point_features(output, field, indices, 1024)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        gradient = torch.randn_like(expected)
        grad_expected, = torch.autograd.grad(expected, features, gradient)
        grad_actual, = torch.autograd.grad(actual, features, gradient)
        torch.testing.assert_close(grad_actual, grad_expected, rtol=1e-5, atol=1e-6)

    def test_fused_fps_matches_reference_including_ties(self):
        from DexGrasp.models.backends.fps_triton import farthest_point_indices_triton
        torch.manual_seed(42)
        for size in (17, 1024, 2048):
            for kind in ('random', 'zero', 'duplicates'):
                points = torch.randn(8, size, 3, device='cuda')
                if kind != 'random':
                    points.zero_()
                if kind == 'duplicates':
                    points[:, ::2] = 1
                count = min(128, size)
                expected = farthest_point_indices(points, count)
                actual = farthest_point_indices_triton(points, count)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_compiled_block_preserves_outputs_gradients_and_state_keys(self):
        for variant in ('object_only_h_less', 'object_direction_adaln_h_less'):
            cfg = replace(small_config(), variant=variant)
            torch.manual_seed(42)
            eager = ConditionalBlock(cfg).cuda()
            compiled = copy.deepcopy(eager)
            compiled.checkpoint_direction_bias = True
            compiled.compile(fullgraph=True, dynamic=False)
            x = torch.randn(2, 21, cfg.width, device='cuda')
            condition = torch.randn(2, cfg.width, device='cuda')
            tokens = (torch.randn(2, cfg.tokens, cfg.width, device='cuda'),)
            geometry = () if cfg.direction_adaln else (torch.randn(2, 21, cfg.tokens, 2, device='cuda'),)
            expected = eager(x, condition, tokens, geometry)
            expected.square().mean().backward()
            actual = compiled(x, condition, tokens, geometry)
            actual.square().mean().backward()
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
            self.assertEqual(list(compiled.state_dict()), list(eager.state_dict()))
            for (name, p), (_, q) in zip(eager.named_parameters(), compiled.named_parameters()):
                self.assertIsNotNone(p.grad, name)
                self.assertIsNotNone(q.grad, name)
                torch.testing.assert_close(q.grad, p.grad, rtol=3e-4, atol=2e-5)

    def test_bfloat16_compilation_and_recompute_preserve_numerics(self):
        for variant, stages in ((v, n) for v in ('object_only_h_less', 'object_direction_adaln_h_less') for n in (1, 3)):
            with self.subTest(variant=variant, stages=stages):
                cfg = replace(small_config(), variant=variant, stages=stages, geometry_source='grasp',
                              self_attention_backend='centered_fp32' if stages == 3 else 'auto')
                torch.manual_seed(71)
                eager = ConditionalBlock(cfg).cuda()
                compiled = copy.deepcopy(eager)
                compiled.checkpoint_direction_bias = True
                compiled.compile(fullgraph=True, dynamic=False)
                x = torch.randn(2, 21*stages, cfg.width, device='cuda')
                condition = torch.randn(2, cfg.width, device='cuda')
                tokens = (torch.randn(2, cfg.tokens, cfg.width, device='cuda'),)
                geometry = () if cfg.direction_adaln else (torch.randn(2, 21, cfg.tokens, 2, device='cuda'),)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    expected = eager(x, condition, tokens, geometry)
                    actual = compiled(x, condition, tokens, geometry)
                expected.float().square().mean().backward()
                actual.float().square().mean().backward()
                # BF16 fusion changes rounding; bound normwise error rather than
                # relative error at individual near-zero entries.
                pairs = [('output', actual, expected)] + [
                    (name, q.grad, p.grad) for (name, p), (_, q) in
                    zip(eager.named_parameters(), compiled.named_parameters())]
                for name, actual_value, expected_value in pairs:
                    self.assertIsNotNone(actual_value, name)
                    self.assertIsNotNone(expected_value, name)
                    if name.endswith('biases.0.2.bias'):
                        # A constant offset per attention head cancels in softmax.
                        # Its exact gradient is zero; BF16 leaves roundoff residuals.
                        self.assertLessEqual(float(actual_value.float().norm()), 1e-5, name)
                        self.assertLessEqual(float(expected_value.float().norm()), 1e-5, name)
                        continue
                    error = (actual_value.float()-expected_value.float()).norm()
                    bound = .02*expected_value.float().norm()+1e-6
                    self.assertLessEqual(float(error), float(bound), name)


class ExecutionConfigTests(unittest.TestCase):
    def test_configuration_does_not_rename_checkpoint_parameters(self):
        model = KeypointModel(small_config(), encoder_factory=FixtureEncoder)
        before = list(model.state_dict())
        configure_execution(model, {**DEFAULT_RUN, 'compile_transformer': True})
        self.assertEqual(list(model.state_dict()), before)


if __name__ == '__main__':
    unittest.main()
