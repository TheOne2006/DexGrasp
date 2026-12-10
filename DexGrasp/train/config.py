"""Resolve training recipes, dataset bindings and registered model configurations."""
from dataclasses import fields
import json
import math
from pathlib import Path

from DexGrasp.models.keypoint_flow.config import ModelConfig, read_model_settings
from DexGrasp.models.registry import config_from_settings, model_branch


DEFAULT_RUN = dict(
    schema_version=1, method='fm', seed=0, device='cuda:0', batch_size=8,
    accumulation=1, max_steps=10000, lr=2e-4, weight_decay=0.01, grad_clip=1.0,
    num_workers=2, precision='float32', save_every=1000, val_every=250,
    val_batches=8, sample_steps=10, teacher_steps=32, teacher_solver='heun',
    full_interval_probability=0.5, observation_cache_size=64, max_open_shards=8,
    initialization='random', freeze_encoders=False, overfit_diagnostic=False,
    dataset_format='data_v1', data_loading='stream', prefetch_factor=2, cpu_threads=4, optimizer='adamw',
    muon_lr=0.02, muon_momentum=0.95, muon_ns_steps=5,
    fps_backend='torch', compile_transformer=False,
    sparse_convolution_mode='default',
    checkpoint_direction_bias=False,
    select_tokens_before_slice=False,
    lr_schedule='constant', warmup_steps=5000, warmup_start_factor=0.2, lr_min=2e-5,
    abort_grad_norm=0.0,
)

BATCH_FIELDS = {'batch_size': 'microbatch_size_per_device', 'accumulation': 'gradient_accumulation_steps'}


def load_config(path):
    path = Path(path).resolve()
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError('expected a training configuration')
    if 'dataset_config' in raw:
        dataset_path = path.parent / raw.pop('dataset_config')
        dataset = json.loads(dataset_path.read_text())
        required = {'dataset_format', 'dataset_root', 'hand_spec'}
        if not isinstance(dataset, dict) or not required <= dataset.keys():
            raise ValueError('dataset_config must define dataset_format, dataset_root and hand_spec')
        if dataset.keys() - (required | {'official_test_root', 'data_audit'}):
            raise ValueError('unknown dataset configuration field')
        if raw.keys() & dataset.keys():
            raise ValueError('dataset bindings must come from exactly one recipe')
        raw['dataset_format'] = dataset.pop('dataset_format')
        for key, value in dataset.items():
            if not isinstance(value, str) or not value:
                raise ValueError(f'dataset_config must specify a path for {key}')
            raw[key] = str(dataset_path.parent / value)
    if 'model_config' in raw and 'model' in raw:
        raise ValueError('use either model_config (a recipe path) or an inline model')
    for internal, public in BATCH_FIELDS.items():
        if public in raw:
            if internal in raw:
                raise ValueError(f'use only one of {public} and {internal}')
            raw[internal] = raw.pop(public)
    if raw.get('dataset_format') in ('data_v2', 'packed_v2'):
        # V2 has no agreed training recipe. Do not inherit the historical V1 experiment budget.
        required = {'batch_size', 'accumulation', 'max_steps', 'optimizer', 'lr', 'weight_decay',
                    'lr_schedule', 'precision'}
        if raw.get('lr_schedule') == 'warmup_cosine':
            required.update(('warmup_steps', 'warmup_start_factor', 'lr_min'))
        missing = {key for key in required if raw.get(key) is None}
        missing.update(key for key, value in raw.items() if value is None and key not in
                       ('initial_checkpoint', 'teacher_checkpoint', 'official_test_root', 'data_audit'))
        if missing:
            names = sorted(BATCH_FIELDS.get(key, key) for key in missing)
            raise ValueError(f'unset V2 training settings: {", ".join(names)}')
    if 'model_config' in raw:
        model_path = raw.pop('model_config')
        if not isinstance(model_path, str) or not model_path:
            raise ValueError('model_config must be a model recipe path')
        raw['model'] = read_model_settings(path.parent / model_path)
    allowed = set(DEFAULT_RUN) | {'consumer_linear', 'pack_spatial_layout', 'tune_transformer_gemm', 'nonempty_sync_bn', 'bf16_gradient_buckets', 'pack_self_qkv', 'checkpoint_ffn', 'bf16_residual', 'float8_ffn', 'cudagraph_blocks', 'fused_bias_mlp', 'fused_centered_attention', 'voxel_backend', 'loss_scale', 'host_prefetch', 'ddp_bucket_mb', 'reuse_block_condition', 'retain_steps', 'observation_geometry', 'cuda_prefetch', 'checkpoint_transformer_blocks', 'model', 'dataset_root', 'hand_spec', 'run_dir',
                                 'checkpoint_dir', 'teacher_checkpoint', 'initial_checkpoint', 'data_audit', 'official_test_root'}
    if set(raw) - allowed:
        raise ValueError(f'unknown config keys: {sorted(set(raw) - allowed)}')
    cfg = {**DEFAULT_RUN, **raw}
    if cfg.get('pack_spatial_layout') and cfg.get('voxel_backend', 'minkowski') == 'minkowski':
        raise ValueError('packed zyx coordinates require an indexed sparse backend')
    if cfg.get('voxel_backend', 'minkowski') not in ('minkowski', 'spconv_tf32', 'spconv_fp16', 'spconv_stencil'):
        raise ValueError('unsupported voxel backend')
    if cfg.get('voxel_backend', 'minkowski') != 'minkowski' and cfg.get('observation_geometry') != 'voxels':
        raise ValueError('indexed sparse backends require cached voxels')
    if type(cfg.get('loss_scale', 1)) is not int or cfg.get('loss_scale', 1) < 1:
        raise ValueError('loss_scale must be a positive integer')
    count = cfg.get('cudagraph_blocks', 0)
    if type(count) is not int or not 0 <= count <= cfg.get('model', {}).get('depth', 8):
        raise ValueError('cudagraph_blocks must fit the transformer depth')
    if count and not cfg['compile_transformer']:
        raise ValueError('CUDA Graph block capture requires compile_transformer')
    if type(cfg.get('fused_centered_attention', False)) is not bool:
        raise ValueError('fused_centered_attention must be boolean')
    if type(cfg.get('host_prefetch', False)) is not bool:
        raise ValueError('host_prefetch must be boolean')
    if type(cfg.get('ddp_bucket_mb', 25)) is not int or cfg.get('ddp_bucket_mb', 25) < 1:
        raise ValueError('ddp_bucket_mb must be positive')
    if cfg.get('reuse_block_condition', 'none') not in ('none', 'kv', 'kv_bias'):
        raise ValueError('reuse_block_condition must select none, kv or kv_bias')
    if type(cfg.get('cuda_prefetch', False)) is not bool:
        raise ValueError('cuda_prefetch must be boolean')
    if cfg['lr_schedule'] not in ('constant', 'warmup_cosine'):
        raise ValueError('unsupported lr_schedule')
    if cfg['lr_schedule'] == 'warmup_cosine':
        if (type(cfg['warmup_steps']) is not int or not 0 < cfg['warmup_steps'] < cfg['max_steps']
                or not 0 < cfg['warmup_start_factor'] <= 1 or not 0 <= cfg['lr_min'] <= cfg['lr']):
            raise ValueError('invalid warmup/cosine settings')
    if cfg['schema_version'] != 1 or cfg['method'] not in ('fm', 'flowmap'):
        raise ValueError('expected v1 fm or flowmap configuration')
    if cfg['initialization'] not in ('random', 'fm_teacher', 'checkpoint', 'pretrained_weights', 'frozen_grasp'):
        raise ValueError('unsupported initialization mode')
    if cfg['initialization'] == 'fm_teacher' and cfg['method'] != 'flowmap':
        raise ValueError('fm_teacher initialization is only for FlowMap')
    for key in ('freeze_encoders', 'overfit_diagnostic', 'compile_transformer', 'checkpoint_direction_bias',
                'select_tokens_before_slice'):
        if type(cfg[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    for key in ('batch_size', 'accumulation', 'max_steps', 'save_every', 'val_every',
                'val_batches', 'sample_steps', 'teacher_steps', 'max_open_shards',
                'prefetch_factor', 'cpu_threads', 'muon_ns_steps'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if 'retain_steps' in cfg:
        steps = cfg['retain_steps']
        if not isinstance(steps, list) or any(
            type(step) is not int or not 0 < step <= cfg['max_steps']
            or (step != cfg['max_steps'] and step % cfg['save_every']) for step in steps
        ):
            raise ValueError('retain_steps must select scheduled checkpoint steps')
    for key in ('num_workers', 'observation_cache_size', 'seed'):
        if type(cfg[key]) is not int or not 0 <= cfg[key] < 2**32:
            raise ValueError(f'{key} must be a nonnegative integer')
    for key in ('lr', 'weight_decay', 'grad_clip', 'full_interval_probability', 'muon_lr', 'muon_momentum', 'abort_grad_norm'):
        if not isinstance(cfg[key], (int, float)) or not math.isfinite(cfg[key]):
            raise ValueError(f'{key} must be finite')
    if cfg['dataset_format'] not in ('data_v1', 'data_v2', 'object_corpus', 'packed', 'packed_v2'):
        raise ValueError('unsupported dataset_format')
    if cfg['data_loading'] not in ('stream', 'gpu_cache', 'host_cache'):
        raise ValueError('data_loading must be stream or gpu_cache')
    if cfg['data_loading'] == 'host_cache' and (
            cfg['dataset_format'] not in ('data_v1', 'data_v2') or cfg['num_workers'] != 0):
        raise ValueError('host_cache uses HDF5 training shards and num_workers=0 to keep one copy per rank')
    geometry = cfg.get('observation_geometry', 'online')
    if geometry not in ('online', 'fps', 'voxels'):
        raise ValueError('observation_geometry must be online, fps or voxels')
    if geometry != 'online':
        model = cfg.get('model', {})
        variant = model.get('variant') or ('full' if model.get('conditioning') is None else None)
        uses_scene = model.get('scene_conditioning', False) or variant in ('full', 'full_h_less')
        if (model.get('family', 'keypoint_flow') != 'keypoint_flow' or cfg['method'] != 'fm'
                or (geometry == 'voxels' and uses_scene and not model.get('shared_scene_backbone'))
                or cfg['num_workers'] or not (cfg['data_loading'] == 'host_cache'
                    or (cfg['data_loading'] == 'stream' and cfg['dataset_format'] in ('packed', 'packed_v2')))):
            raise ValueError('cached geometry requires host-resident HDF5 or packed FM with zero workers and a compatible encoder')
    if cfg['fps_backend'] not in ('torch', 'triton'):
        raise ValueError('fps_backend must be torch or triton')
    if cfg['sparse_convolution_mode'] not in ('default', 'direct', 'copy', 'copy_hidden'):
        raise ValueError('sparse_convolution_mode must be default, direct, copy or copy_hidden')
    if cfg['optimizer'] not in ('adamw', 'muon') or cfg['muon_lr'] <= 0 or not 0 <= cfg['muon_momentum'] < 1:
        raise ValueError('invalid optimizer or Muon settings')
    if cfg['muon_ns_steps'] >= 100:
        raise ValueError('muon_ns_steps must be below 100')
    if cfg['lr'] <= 0 or cfg['grad_clip'] <= 0 or cfg['weight_decay'] < 0:
        raise ValueError('invalid optimizer settings')
    if cfg['abort_grad_norm'] < 0:
        raise ValueError('abort_grad_norm must be nonnegative (zero disables)')
    if not 0 < cfg['full_interval_probability'] <= 1:
        raise ValueError('full interval probability must be in (0, 1]')
    if cfg['precision'] not in ('float32', 'bfloat16') or cfg['teacher_solver'] not in ('euler', 'heun'):
        raise ValueError('unsupported precision or ODE solver')
    model = cfg.get('model', {})
    branch = model_branch(model.get('family', 'keypoint_flow'))
    blocks = cfg.get('checkpoint_transformer_blocks', 0)
    if type(blocks) is not int or blocks < 0:
        raise ValueError('checkpoint_transformer_blocks must be a nonnegative integer')
    depth = model.get('depth', ModelConfig.depth)
    core_depth = 2 if model.get('repeat_middle_pair') else depth - 2
    execution_depth = depth + core_depth * (model.get('core_repeats', 1) - 1)
    if blocks and (branch.config_type is not ModelConfig or blocks > execution_depth):
        raise ValueError('checkpoint_transformer_blocks requires a trainable keypoint Transformer of sufficient depth')
    if set(model) - {f.name for f in fields(branch.config_type)}:
        raise ValueError('unknown model config keys')
    if cfg['method'] not in branch.default_steps:
        raise ValueError(f'method {cfg["method"]!r} is unavailable for the selected model family')
    if hasattr(branch.config_type, 'validate_recipe'):
        branch.config_type.validate_recipe(model, 'data_v2' if cfg['dataset_format'] == 'packed_v2' else cfg['dataset_format'])
    # Hand length is loaded from hand_spec at plan/run time, never guessed here.
    if 'hand_reference_length_m' in model:
        raise ValueError('hand_reference_length_m belongs in the calibrated hand_spec')
    cfg['model'] = model
    for key in ('dataset_root', 'hand_spec', 'run_dir', 'checkpoint_dir'):
        if not isinstance(cfg.get(key), str) or not cfg[key]:
            raise ValueError(f'missing {key}')
        cfg[key] = str((path.parent / cfg[key]).resolve())
    if cfg['run_dir'] == cfg['checkpoint_dir']:
        raise ValueError('run and checkpoint directories must differ')
    teacher = cfg.get('teacher_checkpoint')
    if cfg['method'] == 'flowmap' and not teacher:
        raise ValueError('FlowMap requires a frozen FM teacher checkpoint')
    if teacher:
        cfg['teacher_checkpoint'] = str((path.parent / teacher).resolve())
    initial = cfg.get('initial_checkpoint')
    if (model.get('family') == 'frozen_grasp_residual') != (cfg['initialization'] == 'frozen_grasp'):
        raise ValueError('frozen residual training requires frozen_grasp initialization')
    if (cfg['initialization'] in ('checkpoint', 'pretrained_weights', 'frozen_grasp')) != bool(initial):
        raise ValueError('checkpoint initialization requires initial_checkpoint and vice versa')
    if initial:
        cfg['initial_checkpoint'] = str((path.parent / initial).resolve())
    if cfg.get('data_audit'):
        cfg['data_audit'] = str((path.parent / cfg['data_audit']).resolve())
    if cfg.get('official_test_root'):
        cfg['official_test_root'] = str((path.parent / cfg['official_test_root']).resolve())
    return cfg


def model_config(cfg, hand_spec):
    return config_from_settings(cfg['model'], hand_spec)
