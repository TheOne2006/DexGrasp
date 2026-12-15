"""Joint stage generation and paired shard regressions. No optimizer updates."""
from dataclasses import asdict, dataclass, replace
import json
from itertools import product
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from DexGrasp.train.config import load_config
from DexGrasp.models.shared.conditioning import BlockConditions
from DexGrasp.models.keypoint_flow.config import ModelConfig
from DexGrasp.geometry.frames import STAGE_ORDER
from DexGrasp.data.hdf5 import ThreeStageDataset
from DexGrasp.data.audit import audit_dataset
from DexGrasp.artifacts import sha256
from DexGrasp.geometry.hand import URDFHand
from DexGrasp.models.keypoint_flow.model import KeypointModel
from DexGrasp.models.registry import MODEL_BRANCHES, ModelBranch
from DexGrasp.inference.predict import predict
from DexGrasp.evaluation.physics_input import export_request
from DexGrasp.inference.generate import generate
from DexGrasp.inference.decode import decode_file
from DexGrasp.evaluation.outcomes import evaluate
from DexGrasp.train.distributed import FMLossModule
from DexGrasp.train.batches import streaming_loader
from DexGrasp.train.objectives import fm_pair, flowmap_loss
from DexGrasp.models.checkpoint import load_model
from DexGrasp.train.runner import run
from helpers import FixtureEncoder, condition, dataset_fixture, small_config, run_config


def model_for(variant='object_only', method='fm'):
    cfg = replace(small_config(), stages=3, self_attention_backend='centered_fp32', variant=variant)
    return KeypointModel(cfg, method, encoder_factory=FixtureEncoder)


def paired_shard(root, calibrated_hand=None):
    dataset_fixture(root, raw=True)
    spec_path = root/'hand/hand_spec.json'
    if calibrated_hand is not None:
        spec = json.loads(calibrated_hand.read_text())
        shutil.copyfile(calibrated_hand, spec_path)
        shutil.copyfile(calibrated_hand.parent/spec['urdf'], spec_path.parent/spec['urdf'])
    else:
        spec = json.loads(spec_path.read_text())
        spec['official_from_grasp_rotation'] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        spec_path.write_text(json.dumps(spec))
    hand = URDFHand(spec_path)
    rng = np.random.default_rng(124)
    # Four candidates sharing two observations, with distinct stage poses.
    rotations = np.tile(np.eye(3, dtype='f4'), (4, 3, 1, 1))
    rotations[:, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    t = rng.uniform(0, .05, (4, 3, 3)).astype('f4')
    q = rng.uniform(-.03, .03, (4, 3, 22)).astype('f4')
    if calibrated_hand is not None:
        q = ((hand.lower + hand.upper)/2 + q * (hand.upper - hand.lower)).astype('f4')
    poses = np.array([[hand.world_keypoints(*stage) for stage in zip(r, p, j)]
                      for r, p, j in zip(rotations, t, q)], dtype='f4')
    (root/'shards').mkdir()
    (root/'splits').mkdir()
    with h5py.File(root/'shards/part.h5', 'x') as f:
        f.attrs.update(schema_version=2, stage_order=json.dumps(STAGE_ORDER), hand_spec_sha256=sha256(spec_path))
        obs = f.create_group('observations')
        obs['object_points'] = rng.uniform(-.1, .1, (2, 1024, 3)).astype('f4')
        obs['scene_id'], obs['view_id'] = [b's0', b's1'], [b'v0', b'v0']
        g = f.create_group('grasps')
        g['observation_index'] = np.array([0, 0, 1, 1], dtype='i8')
        g['candidate_id'] = [b'a', b'b', b'c', b'd']
        g['R'], g['t'], g['q'], g['keypoints_gt'] = rotations, t, q, poses
        g['grasp_direction_cmd'] = rotations[:, 1] @ np.asarray(spec['official_from_grasp_rotation'][2], dtype='f4')
        g['h32'] = np.full((4, 1), .02, dtype='f4')
    for split, ids in [('train', (0, 1)), ('test', (2, 3))]:
        (root/'splits'/f'{split}.jsonl').write_text(''.join(
            json.dumps(dict(shard='shards/part.h5', grasp_index=i))+'\n' for i in ids))
    return hand, poses


class ThreeStageModelTests(unittest.TestCase):
    def test_loop_matches_unrolled_outputs_and_sums_shared_gradients(self):
        recipe = Path(__file__).resolve().parents[1]/'config/models/loop/A1.json'
        cfg = replace(ModelConfig.from_file(recipe), width=32, heads=4, tokens=8, backbone_channels=16)
        self.assertEqual(cfg.block_order, (0, 1, 2, 1, 2, 1, 2, 3))
        tied = KeypointModel(cfg, encoder_factory=FixtureEncoder)
        tied.checkpoint_transformer_blocks = 2
        untied = KeypointModel(replace(cfg, depth=8, core_repeats=1, loop_xsa=False, loop_deep_supervision=False),
                               encoder_factory=FixtureEncoder)
        for i in range(1, 7):
            untied.blocks[i].self_attention.exclusive = True
        weights = tied.state_dict()
        for name, tensor in untied.state_dict().items():
            key = name
            if name.startswith('blocks.'):
                _, index, suffix = name.split('.', 2)
                key = f'blocks.{cfg.block_order[int(index)]}.{suffix}'
            tensor.copy_(weights[key])
        inputs, state, time = condition(), torch.randn(2, 3, 21, 3), torch.tensor([.2, .6])
        def backward(model):
            pred = model(state, time, model.encode(inputs))
            pred.square().mean().backward()
            return pred.detach()
        torch.testing.assert_close(backward(tied), backward(untied))
        for i, block in enumerate(tied.blocks):
            copies = [dict(untied.blocks[j].named_parameters()) for j, origin in enumerate(cfg.block_order) if origin == i]
            for name, weight in block.named_parameters():
                torch.testing.assert_close(weight.grad, sum(copy[name].grad for copy in copies))
        with torch.no_grad():
            tied.eval()
            cached = tied.encode(inputs, cache_kv=True)
            self.assertEqual(len(cached.kv), 4)
            torch.testing.assert_close(tied(state, time, cached), tied(state, time, tied.encode(inputs)))
            outputs = tied(state, time, cached, all_loops=True)
            self.assertEqual(len(outputs), 3)
            torch.testing.assert_close(outputs[-1], tied(state, time, cached))
        batch = dict(condition=inputs, keypoints_gt=state)
        with patch('DexGrasp.train.objectives.fm_pair', return_value=(state, time, state)):
            loss = FMLossModule(tied)(batch)
        expected = sum(w * (v-state).square().mean() for w, v in zip((.25,.25,.5), outputs))
        torch.testing.assert_close(loss, expected)

    def test_scene_conditioned_middle_pair_changes_all_three_outputs(self):
        recipes = Path(__file__).resolve().parents[1]/'config/models/loop'
        base = ModelConfig.from_file(recipes/'A1_middle_pair.json')
        cfg = ModelConfig.from_file(recipes/'A1_middle_pair_scene.json')
        self.assertEqual(cfg, replace(base, scene_conditioning=True))
        self.assertEqual(cfg.block_order, (0, 1, 2, 3, 4, 3, 4, 3, 4, 5, 6, 7))
        cfg = replace(cfg, width=32, heads=4, tokens=8, backbone_channels=16)
        model = KeypointModel(cfg, encoder_factory=FixtureEncoder)
        raw = condition(batch=1)
        noise = torch.randn(2, *cfg.state_shape)
        output = predict(model, raw, candidates=2, steps=2, noise=noise)
        moved = raw['scene_points'].clone()
        moved[raw['scene_mask'] == 0] += .05
        changed = predict(model, dict(raw, scene_points=moved), candidates=2, steps=2, noise=noise)
        self.assertEqual(output.shape, (1, 2, 3, 21, 3))
        for stage in range(3):
            self.assertFalse(torch.allclose(output[:, :, stage], changed[:, :, stage]))
        self.assertIsNot(model.scene_encoder, model.object_encoder)
        model.checkpoint_transformer_blocks = 8
        loss = FMLossModule(model)(dict(condition=raw, keypoints_gt=noise[:1]))
        loss.backward()
        for module in (model.object_encoder, model.scene_encoder, *model.head):
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters()))
            self.assertTrue(any(p.grad.abs().sum() > 0 for p in module.parameters()))

    def test_november_pair_recipes_and_shared_grasp_bias(self):
        root = Path(__file__).resolve().parents[1] / 'config/models/paired'
        self.assertEqual({p.stem for p in root.glob('*.json')}, {g+n for g in 'ABD' for n in '12'})
        absolute = torch.randn(2, 3, 21, 3)
        for path in sorted(root.glob('*.json')):
            cfg = ModelConfig.from_file(path, hand_reference_length_m=.204)
            cfg = replace(cfg, width=32, depth=1, heads=4, tokens=8, backbone_channels=16)
            model = KeypointModel(cfg, encoder_factory=FixtureEncoder)
            name = path.stem
            self.assertEqual(cfg.target, 'absolute' if name in ('A1', 'B1') else 'residual')
            self.assertEqual((cfg.direction_adaln, cfg.geometry_bias, cfg.use_gap),
                             (name in ('B1','B2','C1','D1'), name in ('A1','A2','C2','D2'), name[0] == 'D'))
            state = cfg.training_state(absolute)
            torch.testing.assert_close(cfg.absolute_state(state), absolute)
            if name[1] == '2':
                torch.testing.assert_close(state[:, 0], absolute[:, 0] - absolute[:, 1])
            raw = dict(condition(), h32=torch.full((2, 1), .02))
            batch = dict(condition=raw, keypoints_gt=absolute)
            FMLossModule(model)(batch).backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))
            if cfg.geometry_bias:
                context = model.encode(raw)
                attention = model.blocks[0].cross[0]
                with patch.object(attention, 'forward', wraps=attention.forward) as call:
                    model(state, torch.tensor([.2,.6]), context)
                    bias = call.call_args.args[2]
                if cfg.stages == 3:
                    pre, grasp, squeeze = bias.chunk(3, 2)
                    torch.testing.assert_close(pre, grasp)
                    torch.testing.assert_close(squeeze, grasp)

    def test_shared_time_joint_attention_and_three_heads(self):
        state = torch.randn(2, 3, 21, 3)
        noise = torch.randn_like(state)
        mixed, time, velocity = fm_pair(state, noise=noise, time=torch.tensor([.2, .8]))
        for b in range(2):
            torch.testing.assert_close(mixed[b], noise[b].lerp(state[b], time[b]))
        torch.testing.assert_close(velocity, state-noise)
        cond = dict(condition(), h32=torch.tensor([[.03], [.04]]))
        for variant in ('object_only', 'object_only_h_less', 'object_direction_adaln', 'object_direction_adaln_h_less'):
            with self.subTest(variant=variant):
                model = model_for(variant)
                inputs = {k: cond[k] for k in model.cfg.condition_keys}
                output = model(mixed, time, model.encode(inputs))
                self.assertEqual(output.shape, state.shape)
                changed = mixed.clone()
                changed[:, 0] += .25
                other = model(changed, time, model.encode(inputs))
                self.assertFalse(torch.allclose(output[:, 2], other[:, 2], atol=1e-7, rtol=1e-6))
                FMLossModule(model)(dict(condition=inputs, keypoints_gt=state)).backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                for head in model.head:
                    self.assertGreater(head[-1].weight.grad.norm().item(), 0)
                with self.assertRaisesRegex(ValueError, 'shape'):
                    model(state[:, 1], time, model.encode(inputs))

    def test_sampling_candidate_order_and_distillation(self):
        c = dict(condition(), h32=torch.tensor([[.03], [.04]]))
        noise = torch.randn(4, 3, 21, 3)
        teacher = model_for().requires_grad_(False)
        student = model_for(method='flowmap')
        for model in (student, teacher):
            generated = predict(model, c, candidates=2, steps=2, noise=noise)
            self.assertEqual(generated.shape, (2, 2, 3, 21, 3))
            self.assertEqual(model.object_encoder.calls, 1)
            for b in range(2):
                raw = {k: v[b:b+1] for k, v in c.items()}
                expected = predict(model, raw, candidates=2, steps=2, noise=noise[2*b:2*b+2])
                torch.testing.assert_close(expected[0], generated[b])
            shift = torch.tensor([1., -2., .3])
            moved = predict(model, dict(c, object_points=c['object_points'] + shift), candidates=2, steps=2, noise=noise)
            torch.testing.assert_close(moved, generated + shift)
        loss = flowmap_loss(student, teacher, dict(condition=c, keypoints_gt=noise[:2]), steps=2)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        t = torch.tensor([.2, .7])
        torch.testing.assert_close(student(noise[:2], t, student.encode(c), t), noise[:2], atol=0, rtol=0)

    def test_composable_block_conditions(self):
        base = small_config()
        raw = dict(condition(), h32=torch.full((2, 1), .03))
        noise = torch.randn(4, 3, 21, 3)
        for adaln, bias, depth in product((False, True), repeat=3):
            for direction_adaln in ((False, True) if adaln else (False,)):
                switches = BlockConditions(adaln=adaln, direction_adaln=direction_adaln, geometry_bias=bias, depth=depth)
                with self.subTest(switches=switches):
                    cfg = replace(base, variant=None, stages=3, conditioning=switches)
                    model = KeypointModel(cfg, encoder_factory=FixtureEncoder)
                    c = {key: raw[key] for key in cfg.condition_keys}
                    self.assertEqual('grasp_direction_cmd' in c, bias or direction_adaln)
                    self.assertEqual('h32' in c, depth)
                    for block in model.blocks:
                        self.assertEqual(block.modulations is not None, adaln)
                        self.assertEqual(bool(block.biases), bias)
                    self.assertEqual(model.gap is not None, depth)
                    self.assertEqual(model.direction_embedding is not None, direction_adaln)
                    generated = predict(model, c, candidates=2, steps=2, noise=noise)
                    self.assertEqual(generated.shape, (2, 2, 3, 21, 3))
                    loss = FMLossModule(model)(dict(condition=c, keypoints_gt=noise[:2]))
                    loss.backward()
                    for name, parameter in model.named_parameters():
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_per_layer_switches_route_only_selected_embeddings(self):
        switches = [dict(adaln=False, geometry_bias=True), dict(direction_adaln=True, depth=True)]
        cfg = replace(small_config(), variant=None, stages=3, conditioning=switches)
        model = KeypointModel(cfg, encoder_factory=FixtureEncoder)
        state, time = torch.randn(2, 3, 21, 3), torch.tensor([.2, .7])
        raw = dict(condition(), h32=torch.full((2, 1), .02))
        layers = []
        for block in model.blocks:
            block.register_forward_hook(lambda module, inputs, output: layers.append(output.detach()))
        def forward(c, t=time):
            with torch.no_grad():
                return model(state, t, model.encode(c))
        expected = forward(raw)
        changed = forward(dict(raw, h32=raw['h32'] + .1))
        torch.testing.assert_close(layers[0], layers[2], atol=0, rtol=0)
        self.assertFalse(torch.allclose(expected, changed))
        forward(raw, 1-time)
        self.assertFalse(torch.allclose(layers[0], layers[4]))
        self.assertEqual([bool(block.biases) for block in model.blocks], [True, False])
        self.assertEqual(ModelConfig(**asdict(cfg)), cfg)
        with self.assertRaisesRegex(ValueError, 'each Transformer block'):
            replace(cfg, conditioning=switches[:1])
        with self.assertRaisesRegex(ValueError, 'requires AdaLN'):
            replace(cfg, conditioning=dict(direction_adaln=True, adaln=False))

    def test_model_files_and_separate_training_config(self):
        folder = Path(__file__).resolve().parents[1]/'config/models/three_stage'
        files = sorted(folder.glob('[1-4]_*.json'))
        presets = [ModelConfig.from_file(path, hand_reference_length_m=.204) for path in files]
        self.assertEqual([(mc.geometry_bias, mc.direction_adaln, mc.use_gap) for mc in presets],
                         [(True, False, False), (True, False, True), (False, True, False), (False, True, True)])
        self.assertEqual(ModelConfig.from_file(files[0]).state_shape, (3, 21, 3))
        template = folder.parents[1]/'train/three_stage_v2.template.json'
        settings = json.loads(template.read_text())
        self.assertEqual((settings['microbatch_size_per_device'], settings['gradient_accumulation_steps'],
                          settings['checkpoint_transformer_blocks']), (840, 1, 2))
        with self.assertRaisesRegex(ValueError, 'unset V2 training settings.*max_steps'):
            load_config(template)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'run.json'
            recipe = run_config(root)
            recipe.pop('model')
            recipe['microbatch_size_per_device'] = recipe.pop('batch_size')
            recipe['gradient_accumulation_steps'] = recipe.pop('accumulation')
            (root/'architecture.json').write_bytes(files[2].read_bytes())
            recipe.update(dataset_format='data_v2', model_config='architecture.json')
            path.write_text(json.dumps(recipe))
            resolved = load_config(path)
            self.assertEqual(resolved['model'], json.loads(files[2].read_text()))
            for key, internal in [('microbatch_size_per_device', 'batch_size'), ('gradient_accumulation_steps', 'accumulation'),
                                  ('lr', 'lr'), ('weight_decay', 'weight_decay'), ('max_steps', 'max_steps')]:
                self.assertEqual(resolved[internal], recipe[key])
                incomplete = dict(recipe)
                del incomplete[key]
                path.write_text(json.dumps(incomplete))
                with self.assertRaisesRegex(ValueError, internal):
                    load_config(path)

    def test_formal_paired_recipe_binds_official_lists_to_the_dataset(self):
        config_root = Path(__file__).resolve().parents[1] / 'config'
        cfg = load_config(config_root / 'train/formal/Full300_B2.json')
        data = json.loads((config_root / 'data/floating_full300.json').read_text())
        self.assertEqual(cfg['dataset_format'], 'packed_v2')
        self.assertEqual(Path(cfg['official_test_root']),
                         (config_root / 'data' / data['official_test_root']).resolve())
        self.assertEqual(cfg['model']['target'], 'residual')


class PairedDataTests(unittest.TestCase):
    def test_flagged_actuator_squeeze_keeps_raw_fk_and_other_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hand, _ = paired_shard(root)
            path = root/'shards/part.h5'
            with h5py.File(path, 'r+') as f:
                g = f['grasps']
                q = g['q'][0, 2]
                q[0] = hand.upper[0] + .25
                g['q'][0, 2] = q
                g['keypoints_gt'][0, 2] = hand.world_keypoints(g['R'][0, 2], g['t'][0, 2], q)
                g['squeeze_outside_static_limits'] = [True, False, False, False]
            with self.assertRaisesRegex(ValueError, 'outside calibrated'):
                audit_dataset(root, dataset_format='data_v2')
            with h5py.File(path, 'r+') as f:
                f.attrs.update(source_protocol='floating_fc', squeeze_target_policy='source_control')
            self.assertEqual(audit_dataset(root, dataset_format='data_v2')['samples']['train'], 2)
            with h5py.File(path, 'r+') as f:
                f['grasps/squeeze_outside_static_limits'][0] = False
            with self.assertRaisesRegex(ValueError, 'limit flag'):
                audit_dataset(root, dataset_format='data_v2')

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/'dataset'
        self.hand, self.poses = paired_shard(self.root)

    def test_host_cache_matches_scene_inputs_and_targets_with_interleaved_shards(self):
        from DexGrasp.data.host_cache import HostTrainingDataset
        keys = ('object_points', 'scene_points', 'scene_mask', 'h32', 'grasp_direction_cmd')
        first = self.root/'shards/part.h5'
        second = self.root/'shards/second.h5'
        shutil.copyfile(first, second)
        for offset, path in enumerate((first, second)):
            with h5py.File(path, 'r+') as f:
                obj = f['observations/object_points'][:]
                f['observations/scene_points'] = np.tile(obj, (1, 2, 1)) + offset
                mask = np.zeros((len(obj), 2048), dtype='u1')
                mask[:, :512] = 1
                f['observations/scene_mask'] = mask
                f['grasps/h32'][:] = np.arange(4, dtype='f4')[:, None] + offset
        rows = [(second, 3), (first, 1), (second, 0), (first, 0), (second, 2)]
        (self.root/'splits/train.jsonl').write_text(''.join(
            json.dumps(dict(shard=str(path.relative_to(self.root)), grasp_index=i))+'\n' for path, i in rows))
        source = ThreeStageDataset(self.root, 'train', .2, condition_keys=keys,
                                   training_only=True, batched_tensors=True)
        self.addCleanup(source.close)
        order = [3, 1, 0, 4, 0, 2]
        expected = source.__getitems__(order)
        cache = HostTrainingDataset(source)
        self.addCleanup(cache.close)
        self.assertEqual(len(cache.clouds['object_points']), 3)
        actual = cache.__getitems__(order)
        for key in keys:
            self.assertTrue(torch.equal(actual['condition'][key], expected['condition'][key]), key)
        self.assertTrue(torch.equal(actual['keypoints_gt'], expected['keypoints_gt']))

    def test_paired_targets_streaming_and_rejection(self):
        model = model_for('object_direction_adaln_h_less')
        dataset = ThreeStageDataset(self.root, 'train', .2, condition_keys=model.cfg.condition_keys)
        sample = dataset[1]
        self.assertNotIn('h32', sample['condition'])
        self.assertAlmostEqual(sample['h32'].item(), .02)
        np.testing.assert_allclose(sample['keypoints_gt'].numpy() * .2 + sample['metadata']['center_m'].numpy(),
                                   self.poses[1], atol=1e-7)
        cfg = dict(run_config(self.root.parent), dataset_format='data_v2')
        loader = streaming_loader(cfg, model, 1, 0, 0, 1)
        batch = next(iter(loader))
        self.assertEqual(batch['keypoints_gt'].shape, (2, 3, 21, 3))
        samples = loader.dataset.__getitems__([1, 0, 1])
        for sample_index, source_index in enumerate([1, 0, 1]):
            expected = dataset[source_index]
            torch.testing.assert_close(samples['keypoints_gt'][sample_index], expected['keypoints_gt'])
            for key, values in samples['condition'].items():
                torch.testing.assert_close(values[sample_index], expected['condition'][key])
        dataset.close()
        loader.dataset.close()
        identity = audit_dataset(self.root, dataset_format='data_v2')
        self.assertEqual(identity['stage_order'], list(STAGE_ORDER))
        path = self.root/'shards/part.h5'
        with h5py.File(path, 'r+') as f:
            f.attrs['stage_order'] = json.dumps(list(reversed(STAGE_ORDER)))
        with self.assertRaisesRegex(ValueError, 'stage_order'):
            audit_dataset(self.root, dataset_format='data_v2')
        with h5py.File(path, 'r+') as f:
            f.attrs['stage_order'] = json.dumps(STAGE_ORDER)
            f['grasps/keypoints_gt'][0, 2, 1, 0] += .01
        with self.assertRaisesRegex(ValueError, 'FK'):
            audit_dataset(self.root, dataset_format='data_v2')

    def test_scene_shard_shared_origin_and_batched_observation_join(self):
        keys = ('object_points', 'scene_points', 'scene_mask', 'grasp_direction_cmd')
        ds = ThreeStageDataset(self.root, 'train', .2, condition_keys=keys)
        with self.assertRaisesRegex(ValueError, 'observations/scene_points'):
            ds[0]
        path = self.root/'shards/part.h5'
        rng = np.random.default_rng(14)
        scene = rng.uniform(-.2, .2, (2, 2048, 3)).astype('f4')
        mask = np.stack([rng.permutation(np.arange(2048) < 512) for _ in range(2)]).astype('u1')
        with h5py.File(path, 'r+') as f:
            f['observations/scene_points'], f['observations/scene_mask'] = scene, mask
            center = f['observations/object_points'][0].mean(0, dtype=np.float64).astype('f4')
        sample = ds[0]
        np.testing.assert_allclose(sample['condition']['scene_points'], (scene[0] - center)/.2)
        np.testing.assert_array_equal(sample['condition']['scene_mask'], mask[0])
        options = dict(condition_keys=('object_points', 'scene_points'), environment_only=True)
        env = ThreeStageDataset(self.root, 'train', .2, **options)
        env_fast = ThreeStageDataset(self.root, 'train', .2, **options, training_only=True, batched_tensors=True)
        expected = (scene[0, mask[0] == 0][:1024] - center) / .2
        np.testing.assert_array_equal(env[0]['condition']['scene_points'], expected)
        batch_env = env_fast.__getitems__([1, 0, 1])['condition']
        self.assertNotIn('scene_mask', batch_env)
        np.testing.assert_array_equal(batch_env['scene_points'], np.stack([expected] * 3))
        env.close()
        env_fast.close()
        fast = ThreeStageDataset(self.root, 'train', .2, condition_keys=keys, training_only=True, batched_tensors=True)
        batch = fast.__getitems__([1, 0, 1])
        for key in keys:
            torch.testing.assert_close(batch['condition'][key], torch.stack([ds[i]['condition'][key] for i in (1, 0, 1)]))
        ds.close()
        fast.close()
        with h5py.File(path, 'r+') as f:
            f['observations/scene_mask'][0, 0] = 2
        with self.assertRaisesRegex(ValueError, '512 target points'):
            audit_dataset(self.root, dataset_format='data_v2')
        with self.assertRaisesRegex(ValueError, '512 target points'):
            fast.__getitems__([0])
        fast.close()

    def test_official_test_object_excluded(self):
        official = self.root.parent/'official'
        for release in ('DGN_5k', 'objaverse_5k'):
            folder = official/release/'valid_split'
            folder.mkdir(parents=True)
            (folder/'test.json').write_text(json.dumps(['object0']))
        with self.assertRaisesRegex(ValueError, 'official test objects'):
            audit_dataset(self.root, dataset_format='data_v2', official_test_root=official)

    def test_another_family_uses_its_own_model_and_sampler(self):
        # Test-only FM branch with its own config, parameters and deterministic sampler.
        @dataclass
        class FixtureConfig:
            family: str = 'fixture_flow'
            gain: float = .5
            coord_scale_m: float = .2
            condition_keys = ('object_points',)
            checkpoint_schema = 'dexgrasp-fixture'

        class FixtureModel(torch.nn.Module):
            def __init__(self, cfg, method):
                super().__init__()
                self.cfg, self.method = cfg, method
                self.scale = torch.nn.Parameter(torch.tensor(cfg.gain))

            def encode(self, condition):
                return condition['object_points'].mean(1)

            def forward(self, state, time, context):
                return self.scale * state + context[:, None, None]

        def sample(model, condition, *, steps, candidates, noise=None):
            size = len(condition['object_points']) * candidates
            return torch.full((size, 3, 21, 3), steps * model.scale.item())

        branch = ModelBranch(FixtureConfig, FixtureModel, sample, {'fm': 7})
        cfg = run_config(self.root.parent)
        cfg.update(dataset_format='data_v2', model={'family': 'fixture_flow'}, max_steps=1)
        path = self.root.parent/'fixture.json'
        path.write_text(json.dumps(cfg))
        with patch.dict(MODEL_BRANCHES, fixture_flow=branch), patch.object(torch.optim.AdamW, 'step', return_value=None):
            run(load_config(path))
            checkpoint = Path(cfg['checkpoint_dir'])/'last.pt'
            loaded, _ = load_model(checkpoint, 'cpu')
            self.assertIsInstance(loaded, FixtureModel)
            points = torch.zeros(2, 1024, 3)
            pred = predict(loaded, {'object_points': points}, candidates=2)
            torch.testing.assert_close(pred, torch.full((2, 2, 3, 21, 3), .7))
            output = self.root.parent/'branch.h5'
            generate(checkpoint, self.root, output, candidates=2)
            with h5py.File(output) as f:
                self.assertEqual(f.attrs['model_family'], 'fixture_flow')
                self.assertEqual(f.attrs['steps'], 7)
                self.assertFalse(f.attrs['direction_conditioned'])

    def test_single_device_checkpoint_round_trip_without_optimizer_updates(self):
        cfg = run_config(self.root.parent)
        cfg.update(dataset_format='data_v2', max_steps=1)
        architecture = cfg.pop('model')
        architecture.update(stages=3, self_attention_backend='centered_fp32', conditioning=dict(geometry_bias=True,
                            direction_adaln=True, depth=True))
        model_file = self.root.parent/'model.json'
        model_file.write_text(json.dumps(architecture))
        cfg['model_config'] = model_file.name
        run_file = self.root.parent/'run.json'
        run_file.write_text(json.dumps(cfg))
        cfg = load_config(run_file)
        with patch.object(torch.optim.AdamW, 'step', return_value=None):
            run(cfg, encoder_factory=FixtureEncoder)
        model, state = load_model(Path(cfg['checkpoint_dir'])/'last.pt', 'cpu', encoder_factory=FixtureEncoder)
        self.assertEqual(model.cfg.state_shape, (3, 21, 3))
        self.assertEqual(state['schema'], 'dexgrasp-v2')
        self.assertEqual(model.cfg.conditioning, BlockConditions(geometry_bias=True, direction_adaln=True, depth=True))

    def test_checkpoint_sampling_decode_and_controls(self):
        identity = audit_dataset(self.root, dataset_format='data_v2')
        identity['hand_urdf_sha256'] = sha256(self.hand.urdf_path)
        model = model_for()
        checkpoint = self.root.parent/'random.pt'
        torch.save(dict(schema='dexgrasp-v2', method='fm', model=model.state_dict(), model_config=asdict(model.cfg),
                        hand_spec_sha256=sha256(self.hand.spec_path), data_identity=identity), checkpoint)
        output = self.root.parent/'samples.h5'
        generate(checkpoint, self.root, output, candidates=1, steps=2, palm_gap_m=.05, encoder_factory=FixtureEncoder)
        with h5py.File(output, 'r+') as f:
            self.assertEqual(f['K'].shape, (2, 1, 3, 21, 3))
            self.assertEqual(json.loads(f.attrs['stage_order']), list(STAGE_ORDER))
            np.testing.assert_allclose(f['h32_cmd'][:], .05)
            np.testing.assert_allclose(f['h32_gt'][:], .02)
            # Feed known poses and one degenerate squeeze to assess decoding independently of random weights.
            f['K'][:, 0] = self.poses[2:]
            f['K'][1, 0, 2] = 0.
        decoded = self.root.parent/'poses.jsonl'
        decode_file(output, decoded)
        rows = [json.loads(line) for line in decoded.read_text().splitlines()]
        self.assertTrue(rows[0]['ik_success'])
        self.assertFalse(rows[1]['ik_success'])
        self.assertTrue(rows[1]['stages']['grasp']['ik_success'])
        self.assertFalse(rows[1]['stages']['squeeze']['ik_success'])
        self.assertLess(rows[0]['direction_error_deg'], .01)
        report = evaluate(decoded)
        self.assertEqual(report['candidates'], 2)
        self.assertEqual(report['stage_ik_success_rate']['squeeze'], .5)
        self.assertEqual(report['raw_direction_pass_rate'], 1.)
        self.assertEqual(report['decoded_direction_pass_rate'], 1.)
        transform = dict(world_from_input_R=np.eye(3).tolist(), world_from_input_t=[.5, 0, 0],
                         official_from_decoded_R=self.hand.spec['official_from_grasp_rotation'])
        req = export_request(decoded, self.root.parent/'controls.json', protocol='floating', hand_xml='fixture.xml',
                             joint_names=self.hand.spec['joint_order'], scenes={'s1': 's1.npy'}, frame_transforms={'s1': transform})
        first, failed = req['candidates']
        for name in STAGE_ORDER:
            np.testing.assert_allclose(first[name]['t'], np.array(rows[0]['stages'][name]['t']) + [.5, 0, 0])
        self.assertIn('invalid_reason', failed)
