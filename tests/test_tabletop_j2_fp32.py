"""Tabletop profile and first sparse convolution contracts, without a CUDA device."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from DexGrasp.train.config import load_config
from DexGrasp.train.execution_profiles import J2, apply_profile


PROFILE = 'TabletopJ2FP32_12'


class TabletopJ2FP32Tests(unittest.TestCase):
    def test_only_backend_and_recompute_change(self):
        raw = dict(voxel_backend='spconv_fp32', batch_size=704, accumulation=1,
                   loss_scale=1, checkpoint_transformer_blocks=5)
        initial = raw.copy()
        expected = dict(apply_profile(raw, 'J2'), voxel_backend='spconv_fp32',
                        checkpoint_transformer_blocks=12)
        self.assertEqual(len(J2), 12)
        self.assertEqual(apply_profile(raw, PROFILE), expected)
        self.assertEqual(apply_profile(expected, PROFILE), expected)
        self.assertEqual(raw, initial)
        self.assertEqual(J2['voxel_backend'], 'spconv_stencil')
        self.assertEqual(J2['checkpoint_transformer_blocks'], 5)

    def test_loaded_recipe_and_cli_override(self):
        recipe = Path(__file__).resolve().parents[1] / 'config/train/formal/Final_tabletop.json'
        raw = json.loads(recipe.read_text())
        for key in ('model_config', 'dataset_config'):
            raw[key] = str((recipe.parent / raw[key]).resolve())
        raw.update(batch_size=704, voxel_backend='spconv_fp32')
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'tabletop.json'
            path.write_text(json.dumps(raw))
            cfg = load_config(path, execution_profile=PROFILE)
            self.assertEqual({k: cfg[k] for k in J2}, dict(J2, voxel_backend='spconv_fp32',
                                                         checkpoint_transformer_blocks=12))
            self.assertEqual(cfg['batch_size'], 704)
            self.assertEqual(cfg['model']['self_attention_backend'], 'centered_fp32')
            self.assertTrue(cfg['model']['scene_conditioning'])
            self.assertTrue(cfg['model']['shared_scene_backbone'])
            with self.assertRaisesRegex(ValueError, 'overwrite spconv_fp32'):
                load_config(path, execution_profile='J2')
            path.write_text(json.dumps(dict(raw, observation_geometry='online')))
            with self.assertRaisesRegex(ValueError, 'require cached voxels'):
                load_config(path, execution_profile=PROFILE)

    def test_packed_and_unpacked_inputs_preserve_fractional_scene_features(self):
        from DexGrasp.models.backends import sparse_unet

        class FirstLayer(Exception):
            pass

        pkg = ModuleType('spconv')
        pkg.constants = ModuleType('spconv.constants')
        pkg.pytorch = ModuleType('spconv.pytorch')
        pkg.pytorch.SparseConvTensor = lambda features, indices, shape, count: SimpleNamespace(
            features=features, indices=indices)
        modules = {'spconv': pkg, 'spconv.pytorch': pkg.pytorch, 'spconv.constants': pkg.constants}
        xyz = torch.tensor([[0, -17, 0, 1], [0, 1, -2, 7], [1, -1, 3, 2]], dtype=torch.int32)
        features = torch.tensor([[.75], [0.], [1.]])
        zyx = torch.tensor([[0, 1, 16, 15], [0, 7, 14, 33], [1, 2, 3, 15]], dtype=torch.int32)
        with patch.dict('sys.modules', modules):
            for packed in (False, True):
                batch = dict(voxel_coordinates=xyz, voxel_features=features, token_centers=torch.zeros(2, 2, 3))
                if packed:
                    batch.update(voxel_coordinates=zyx, spconv_shape=[16, 32, 48])
                for mode, dtype, tf32 in [('spconv_tf32', torch.float32, True),
                                          ('spconv_fp32', torch.float32, False),
                                          ('spconv_fp16', torch.float16, False)]:
                    with self.subTest(mode=mode, packed=packed), patch.object(
                            sparse_unet, '_conv', side_effect=FirstLayer) as conv:
                        with self.assertRaises(FirstLayer):
                            sparse_unet.selected_features(SimpleNamespace(conv0p1s1=object()), batch, mode)
                        sparse, _, width, level, precision = conv.call_args.args
                        self.assertEqual((width, level, precision), (5, 0, dtype))
                        self.assertIs(pkg.constants.SPCONV_ALLOW_TF32, tf32)
                        self.assertIs(sparse.features, features)
                        self.assertTrue(torch.equal(sparse.indices[:, 0], xyz[:, 0]))
                        self.assertTrue(torch.all((sparse.indices[:, [3, 2, 1]] - xyz[:, 1:]) % 16 == 0))
                        self.assertTrue(torch.all(sparse.indices >= 0))
                        if packed:
                            self.assertIs(sparse.indices, zyx)
        torch.testing.assert_close(features, torch.tensor([[.75], [0.], [1.]]))
