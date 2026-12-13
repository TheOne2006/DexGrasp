"""Additional invariants for the audited Tabletop spconv DDP run."""
import torch


def missing_gradients(model):
    return [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]


def validate_cursor(saved, step, world, batch):
    if (saved.get('world_size') != world or saved.get('global_batch_size') != batch
            or saved.get('samples_consumed') != step * batch
            or saved.get('sampler') != 'global-epoch-stream-v1'
            or saved.get('sync_batchnorm') is not True
            or len(saved.get('rank_rng', [])) != world):
        raise ValueError('Tabletop resume cursor, world, sampler, BN or rank RNG mismatch')


def validate_adamw(model, optimizer, step):
    params = [p for p in model.parameters() if p.requires_grad]
    if len(optimizer.state) != len(params):
        raise RuntimeError('incomplete AdamW state')
    counters = torch.stack([optimizer.state[p]['step'] for p in params])
    if not (counters == step).all().item():
        raise RuntimeError('inconsistent AdamW step')
    return len(params)
