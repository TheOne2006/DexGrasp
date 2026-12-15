"""Plan and execute single-device supervised training and distillation."""
from dataclasses import asdict
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from DexGrasp.train.config import model_config
from DexGrasp.data.hdf5 import hdf5_dataset
from DexGrasp.data.audit import audit_dataset
from DexGrasp.artifacts import sha256
from DexGrasp.geometry.hand import URDFHand
from DexGrasp.models.registry import build_model, model_branch, configure_execution
from DexGrasp.inference.sampling import sample_model, evaluation
from DexGrasp.train.objectives import fm_loss, flowmap_loss
from DexGrasp.train.optimizers import make_optimizer
from DexGrasp.train.schedule import apply_learning_rate
from DexGrasp.data.device import device_batches, move_batch
from DexGrasp.train.checkpoints import ARCHIVE_EVERY, atomic_checkpoint
from DexGrasp.provenance import source_state, runtime_identity
from DexGrasp.train.initialization import load_teacher, initialize_student, initialize_checkpoint, train_mode
from DexGrasp.train.batches import ResumeBatchSampler, training_collate
from DexGrasp.data.host_cache import HostTrainingDataset


def plan(cfg):
    blockers, resolved = [], None
    try:
        hand = URDFHand(cfg['hand_spec'])
        resolved = asdict(model_config(cfg, hand.spec))
        if sha256(cfg['hand_spec']) != sha256(Path(cfg['dataset_root'])/'hand/hand_spec.json'):
            blockers.append('configured hand spec differs from dataset hand spec')
    except (ValueError, OSError, KeyError, TypeError) as exc:
        blockers.append(f'hand calibration: {exc}')
    try:
        scale = cfg['model'].get('coord_scale_m', 0.2)
        if cfg.get('dataset_format') in ('packed', 'packed_v2'):
            from DexGrasp.data.formal_corpus import verified_packed_identity
            dataset = verified_packed_identity(cfg['dataset_root'], scale,
                paired=cfg['dataset_format'] == 'packed_v2', official_test_root=cfg.get('official_test_root'))
        else:
            dataset = audit_dataset(cfg['dataset_root'], scale, deep=False,
                dataset_format=cfg.get('dataset_format', 'data_v1'), official_test_root=cfg.get('official_test_root'))
    except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
        dataset = None
        blockers.append(f'dataset: {exc}')
    if model_branch(cfg['model'].get('family', 'keypoint_flow')).requires_minkowski:
        if importlib.util.find_spec('MinkowskiEngine') is None:
            blockers.append('MinkowskiEngine is not installed in this Python environment')
        else:
            try:
                import MinkowskiEngine as ME
                if torch.device(cfg['device']).type == 'cuda' and not ME.is_cuda_available():
                    blockers.append('MinkowskiEngine was built CPU-only; this configuration requests CUDA')
            except (ImportError, OSError, RuntimeError) as exc:
                blockers.append(f'MinkowskiEngine extension cannot load: {exc}')
    if torch.device(cfg['device']).type == 'cuda' and not torch.cuda.is_available():
        blockers.append('CUDA unavailable in this Python environment')
    if cfg['method'] == 'flowmap' and not Path(cfg['teacher_checkpoint']).is_file():
        blockers.append('frozen FM teacher checkpoint is missing')
    if cfg.get('initialization') in ('checkpoint', 'pretrained_weights', 'frozen_grasp') and not Path(cfg['initial_checkpoint']).is_file():
        blockers.append('initial checkpoint is missing')
    return dict(status='blocked' if blockers else 'ready', training_started=False, blockers=blockers,
                config=cfg, model=resolved, dataset=dataset,
                effective_batch_size=cfg['batch_size']*cfg['accumulation'],
                evaluation_protocol='FM velocity MSE / FlowMap paired endpoint MSE are diagnostics; physical success is separate')


def autocast(cfg, device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg['precision'] == 'bfloat16')


@torch.no_grad()
def reconstruction_metrics(model, loader, cfg, device, *, seed=20000):
    """Paired MPJPE of generated endpoints; one random candidate per condition, no ranking."""
    distances = []
    devices = [device.index or 0] if device.type == 'cuda' else []
    with evaluation(model), torch.random.fork_rng(devices=devices):
        torch.manual_seed(cfg['seed']+seed)
        for batch in loader:
            batch = move_batch(batch, device)
            with autocast(cfg, device):
                predicted = sample_model(model, batch['condition'], steps=cfg['sample_steps'])
            target = batch['keypoints_gt']
            if hasattr(model.cfg, 'absolute_target'):
                target = model.cfg.absolute_target(target)
            distance = (predicted-target).norm(dim=-1)*model.cfg.coord_scale_m*1000
            distances.append(distance.cpu())
    values = torch.cat(distances)
    return dict(mpjpe_mm=float(values.mean()), p95_keypoint_mm=float(torch.quantile(values.flatten(), .95)),
                max_sample_mpjpe_mm=float(values.flatten(1).mean(-1).max()))


@torch.no_grad()
def validate(model, loader, cfg, device):
    total, count = 0., 0
    devices = [device.index or 0] if device.type == 'cuda' else []
    with evaluation(model), torch.random.fork_rng(devices=devices):
        torch.manual_seed(cfg['seed']+10000)
        for i, batch in enumerate(loader):
            if i >= cfg['val_batches']:
                break
            batch = move_batch(batch, device)
            with autocast(cfg, device):
                if model.method == 'fm':
                    loss = fm_loss(model, batch)
                else:
                    # No held-out teacher trajectories are used as distillation supervision.
                    generated = sample_model(model, batch['condition'], steps=cfg['sample_steps'])
                    target = batch['keypoints_gt']
                    if hasattr(model.cfg, 'absolute_target'):
                        target = model.cfg.absolute_target(target)
                    loss = (generated-target).square().mean()
            n = len(batch['keypoints_gt'])
            total += float(loss)*n
            count += n
    if not count or not np.isfinite(total):
        raise ValueError('empty or nonfinite validation')
    return total/count


def run(cfg, *, resume=None, stop_after=None, encoder_factory=None):
    hand = URDFHand(cfg['hand_spec'])
    hand_hash = sha256(cfg['hand_spec'])
    if hand_hash != sha256(Path(cfg['dataset_root'])/'hand/hand_spec.json'):
        raise ValueError('configured and dataset hand spec differ')
    mc = model_config(cfg, hand.spec)
    dataset_format = cfg.get('dataset_format', 'data_v1')
    identity = audit_dataset(cfg['dataset_root'], mc.coord_scale_m, deep=True, dataset_format=dataset_format,
                             official_test_root=cfg.get('official_test_root'))
    identity['hand_urdf_sha256'] = sha256(hand.urdf_path)
    source = source_state()
    runtime = runtime_identity()
    device = torch.device(cfg['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if device.type == 'cuda' and cfg['precision'] == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 is unsupported on the selected CUDA device')
    run_dir, ckpt_dir = Path(cfg['run_dir']), Path(cfg['checkpoint_dir'])
    if run_dir == ckpt_dir:
        raise ValueError('run and checkpoint directories must differ')
    if not resume and any(p.exists() and any(p.iterdir()) for p in (run_dir, ckpt_dir)):
        raise FileExistsError('run/checkpoint directory is nonempty; use a new run ID or --resume')
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    model = build_model(mc, cfg['method'], encoder_factory=encoder_factory).to(device)
    initial_hash = None
    if cfg.get('initialization') in ('checkpoint', 'pretrained_weights', 'frozen_grasp'):
        initial_hash = initialize_checkpoint(model, cfg['initial_checkpoint'], identity, hand_hash,
                                             pretrained=cfg['initialization'] == 'pretrained_weights')
    teacher = None
    teacher_hash = None
    if cfg['method'] == 'flowmap':
        teacher = load_teacher(cfg, identity, hand_hash, device, encoder_factory)
        if asdict(teacher.cfg) != asdict(mc):
            raise ValueError('v1 teacher/student must share the same variant, model dimensions and geometry scales')
        teacher_hash = sha256(cfg['teacher_checkpoint'])
        if cfg.get('initialization', 'random') == 'fm_teacher':
            initialize_student(model, teacher)
    if cfg.get('freeze_encoders', False):
        if not hasattr(model, 'feature_encoders'):
            raise ValueError(f'{mc.family} does not expose encoders to freeze')
        for encoder in model.feature_encoders():
            encoder.requires_grad_(False)
    configure_execution(model, cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(model, cfg, fused=device.type == "cuda")
    start, best = 0, float('inf')
    if resume:
        state = torch.load(resume, map_location='cpu', weights_only=False)
        if state.get('schema') != mc.checkpoint_schema or state['config'] != cfg or state['data_identity'] != identity:
            raise ValueError('resume requires identical config/data identity')
        if state['source']['source_sha256'] != source['source_sha256'] or state['teacher_sha256'] != teacher_hash:
            raise ValueError('source or teacher changed; start a separate run')
        if state.get('initial_checkpoint_sha256') != initial_hash:
            raise ValueError('initial checkpoint changed; start a separate run')
        if state['runtime'] != runtime:
            raise ValueError('runtime/native extension changed; start a separate run')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        start, best = state['step'], state['best_val']
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    if start >= cfg['max_steps']:
        raise ValueError('checkpoint already reached max_steps')
    if stop_after is not None and not start < stop_after <= cfg['max_steps']:
        raise ValueError('stop_after must be after the resumed step and at most max_steps')
    use_host_cache = cfg.get('data_loading') == 'host_cache'
    datasets = {s: hdf5_dataset(dataset_format)(cfg['dataset_root'], s, mc.coord_scale_m,
                               observation_cache_size=cfg['observation_cache_size'],
                               max_open_shards=cfg['max_open_shards'],
                               condition_keys=mc.condition_keys, training_only=use_host_cache,
                               environment_only=getattr(mc, 'optional_environment', False),
                               batched_tensors=use_host_cache) for s in ('train',)}
    if use_host_cache:
        datasets['train'] = HostTrainingDataset(datasets['train'])
        if cfg.get('observation_geometry', 'online') != 'online':
            from DexGrasp.data.observation_geometry import GeometryTrainingDataset
            datasets['train'] = GeometryTrainingDataset(datasets['train'], model, cfg)
    sampler = ResumeBatchSampler(len(datasets['train']), cfg['batch_size'], cfg['seed'],
                                start*cfg['accumulation'], (cfg['max_steps']-start)*cfg['accumulation'])
    loader_options = dict(num_workers=cfg['num_workers'], pin_memory=device.type == 'cuda',
                          persistent_workers=cfg['num_workers'] > 0)
    if use_host_cache:
        loader_options['collate_fn'] = training_collate
    # Separate RNGs avoid loader iterator creation consuming model noise/time RNG state.
    train_loader = DataLoader(datasets['train'], batch_sampler=sampler,
                              generator=torch.Generator().manual_seed(cfg['seed']), **loader_options)
    val_loader = DataLoader(datasets['train'], batch_size=cfg['batch_size'], shuffle=False,
                            generator=torch.Generator().manual_seed(cfg['seed']+1), **loader_options)
    diagnostic_loader = DataLoader(datasets['train'], batch_size=cfg['batch_size'], shuffle=False,
                                   generator=torch.Generator().manual_seed(cfg['seed']+2), **loader_options)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Legacy val_every/val_batches configuration keys now control train-only diagnostics.
    val_name = 'train_velocity_mse' if cfg['method'] == 'fm' else 'train_paired_endpoint_mse_diagnostic'
    overfit = cfg.get('overfit_diagnostic', False)
    selection_metric = 'train_mpjpe_mm' if overfit else val_name
    if not resume:
        provenance = dict(config=cfg, model_config=asdict(mc), source=source, data_identity=identity,
                          hand_spec=hand.spec, teacher_sha256=teacher_hash, runtime=runtime,
                          validation_metric=val_name, checkpoint_selection_metric=selection_metric,
                          initialization=cfg.get('initialization', 'random'),
                          initial_checkpoint_sha256=initial_hash,
                          trainable_parameters=sum(p.numel() for p in trainable),
                          frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                          frozen_teacher_parameters=sum(p.numel() for p in teacher.parameters()) if teacher else 0,
                          physical_success_evaluated=False,
                          teacher_supervision_split='train' if teacher is not None else None)
        with (run_dir/'provenance.json').open('x') as stream:
            json.dump(provenance, stream, indent=2, allow_nan=False)
    iterator = device_batches(train_loader, device, prefetch=cfg.get('cuda_prefetch', False))
    train_mode(model, cfg)
    started = time.monotonic()
    try:
        with (run_dir/'metrics.jsonl').open('a') as log:
            if overfit and not resume:
                initial = reconstruction_metrics(model, diagnostic_loader, cfg, device)
                log.write(json.dumps(dict(step=0, train_reconstruction=initial))+'\n')
                log.flush()
            for step in range(start+1, cfg['max_steps']+1):
                train_mode(model, cfg)
                if cfg['lr_schedule'] != 'constant':
                    apply_learning_rate(optimizer, cfg, step-1)
                optimizer.zero_grad(set_to_none=True)
                total = 0.
                for _ in range(cfg['accumulation']):
                    batch = next(iterator)
                    with autocast(cfg, device):
                        if cfg['method'] == 'fm':
                            loss = fm_loss(model, batch, grasp_condition_sampling=cfg.get('grasp_condition_sampling', 'legacy'))
                        else:
                            loss = flowmap_loss(model, teacher, batch, steps=cfg['teacher_steps'],
                                                solver=cfg['teacher_solver'],
                                                full_interval_probability=cfg['full_interval_probability'])
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite training loss')
                    (loss/cfg['accumulation']).backward()
                    total += float(loss.detach())/cfg['accumulation']
                    del loss
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
                optimizer.step()
                record = dict(step=step, loss=total, grad_norm=float(norm), seconds=time.monotonic()-started)
                improved = False
                if step % cfg['val_every'] == 0 or step == cfg['max_steps']:
                    value = validate(model, val_loader, cfg, device)
                    record[val_name] = value
                    if overfit:
                        record['train_reconstruction'] = reconstruction_metrics(model, diagnostic_loader, cfg, device)
                        value = record['train_reconstruction']['mpjpe_mm']
                    improved = value < best
                    best = min(best, value)
                log.write(json.dumps(record, allow_nan=False)+'\n')
                log.flush()
                if improved or step % cfg['save_every'] == 0 or step % ARCHIVE_EVERY == 0 or step == cfg['max_steps'] or step == stop_after:
                    state = dict(schema=mc.checkpoint_schema, method=cfg['method'], step=step, config=cfg,
                                 model_config=asdict(mc), model=model.state_dict(), optimizer=optimizer.state_dict(),
                                 source=source, data_identity=identity, hand_spec_sha256=hand_hash,
                                 teacher_sha256=teacher_hash, best_val=best, validation_metric=val_name,
                                 checkpoint_selection_metric=selection_metric,
                                 initial_checkpoint_sha256=initial_hash,
                                 runtime=runtime,
                                 torch_rng=torch.get_rng_state(),
                                 cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])
                    atomic_checkpoint(ckpt_dir/'last.pt', state)
                    if improved:
                        atomic_checkpoint(ckpt_dir/'best.pt', state)
                if step == stop_after:
                    break
    finally:
        for dataset in datasets.values():
            dataset.close()
    return dict(status='completed' if step == cfg['max_steps'] else 'paused', method=cfg['method'], steps=step, best_val=best,
                validation_metric=val_name, checkpoint_selection_metric=selection_metric,
                best_selection_value=best, physical_success_rate=None)
