"""Explicit optimizer/RNG-preserving forks for attention numerical repairs."""
from pathlib import Path
import torch
from DexGrasp.models.registry import config_from_settings


def validate_recovery(state, cfg, identity, runtime, world, hand_hash, initial_hash, *, resize_batch=False):
    """Permit new output paths and either a batch resize or a numerical repair.

    Source changes are intentional for a recovery fork, recorded in provenance;
    ordinary --resume continues to require byte-identical source and recipe.
    """
    schema = config_from_settings(state['model_config']).checkpoint_schema if 'model_config' in state else 'dexgrasp-v1'
    if (state.get('schema') != schema or state.get('method') != 'fm'
            or state['data_identity'] != identity or state['runtime'] != runtime
            or state['distributed']['world_size'] != world
            or state['hand_spec_sha256'] != hand_hash
            or state['initial_checkpoint_sha256'] != initial_hash):
        raise ValueError('recovery requires identical data/runtime/hand/parent/world size')
    old, new = dict(state['config']), dict(cfg)
    for key in ('run_dir', 'checkpoint_dir'):
        if Path(old[key]).resolve() == Path(new[key]).resolve():
            raise ValueError('recovery requires new output directories')
        old.pop(key); new.pop(key)
    parent_global = old['batch_size']*world*old['accumulation']
    if resize_batch:
        if old.pop('batch_size') == new.pop('batch_size'):
            raise ValueError('batch resize requires a different per-rank batch size')
    else:
        old.pop('abort_grad_norm', None); new.pop('abort_grad_norm', None)
        for config in (old, new):
            config['model'] = dict(config['model'])
            config['model'].pop('self_attention_backend', None)
    if old != new:
        raise ValueError('recovery cannot change training recipe or model architecture')
    if state['distributed']['global_batch_size'] != parent_global:
        raise ValueError('recovery global batch mismatch')
    if len(state['distributed']['rank_rng']) != world:
        raise ValueError('recovery requires RNG state for every rank')
    for section in ('model', 'optimizer'):
        def check(value):
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                raise ValueError(f'nonfinite recovery {section} state')
            if isinstance(value, dict):
                for child in value.values(): check(child)
            elif isinstance(value, (list, tuple)):
                for child in value: check(child)
        check(state[section])
