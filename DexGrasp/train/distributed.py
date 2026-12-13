"""Distributed FM execution, exact continuation and checkpoint publication."""
import argparse
import ctypes
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from DexGrasp.train.config import load_config, model_config
from DexGrasp.data.audit import audit_dataset
from DexGrasp.artifacts import sha256
from DexGrasp.data.audit_receipt import verified_identity
from DexGrasp.geometry.hand import URDFHand
from DexGrasp.models.registry import build_model, configure_execution
from DexGrasp.train.objectives import draw_grasp_modes, fm_loss
from DexGrasp.train.optimizers import make_optimizer
from DexGrasp.train.schedule import apply_learning_rate
from DexGrasp.data.device import device_batches, host_prefetched_batches
from DexGrasp.train.checkpoints import atomic_checkpoint
from DexGrasp.train.runner import autocast
from DexGrasp.train.initialization import initialize_checkpoint
from DexGrasp.provenance import runtime_identity, source_state
from DexGrasp.train.recovery import validate_recovery
from DexGrasp.train.batches import GlobalBatchStream, streaming_loader, cache_training_data, cached_batch


def local_device_index():
    # scripts/2026-11-10/train_fm_ddp.py isolates one GPU before Torch import. Also support
    # direct module launches where all local GPUs remain visible.
    return 0 if os.environ.get('DEXGRASP_ISOLATED_GPU') == '1' else int(os.environ.get('LOCAL_RANK', 0))


class FMLossModule(nn.Module):
    """Encoding and the velocity network must both execute inside DDP.forward."""
    def __init__(self, model, failure_frames=None):
        super().__init__()
        self.model = model
        self.failure_frames = failure_frames

    def forward(self, batch):
        return fm_loss(self.model, batch, failure_frames=self.failure_frames)


def save_failure_capture(folder, rank, model, frames, step, samples_before_step, seed):
    """Store the failing forward's tensors and weights separately from resumable checkpoints."""
    folder.mkdir(parents=True, exist_ok=True)
    values = [{k: v.cpu() for k, v in frame.items()} for frame in frames]
    artifacts = [(f'rank_{rank}.pt', dict(step=step, rank=rank, seed=seed, frames=values,
                                          samples_before_step=samples_before_step))]
    if rank == 0:
        artifacts.append(('forward_weights.pt', dict(model=model.state_dict(), step=step,
            last_applied_update=step-1, normalization_buffers='after failed forward; diagnostic state')))
    for name, value in artifacts:
        dest = folder/name
        temp = dest.with_suffix('.partial')
        torch.save(value, temp)
        os.replace(temp, dest)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch']); torch.cuda.set_rng_state(state['cuda'])


def state_digest(model):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run(cfg, *, resume=None, stop_after=None, fork_from=None, resize_from=None, execution_profile=None):
    if sum(path is not None for path in (resume, fork_from, resize_from)) > 1:
        raise ValueError('choose only one checkpoint continuation mode')
    if cfg.get('dataset_format', 'data_v1') == 'object_corpus':
        raise ValueError('Formal corpus training requires audited packed tables')
    if cfg.get('dataset_format') in ('packed', 'packed_v2') and cfg['data_loading'] != 'stream':
        raise ValueError('Packed corpus requires streaming input')
    tabletop_checks = execution_profile == 'TabletopJ2FP32_12' and cfg.get('all_rank_update_audit')
    if cfg.get('voxel_backend') == 'spconv_fp32' and cfg.get('all_rank_update_audit') and not tabletop_checks:
        raise ValueError('audited spconv_fp32 requires --execution-profile TabletopJ2FP32_12')
    if tabletop_checks:
        from DexGrasp.train.tabletop_checks import missing_gradients, validate_cursor, validate_adamw
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    if world < 1 or not 0 <= rank < world:
        raise ValueError('invalid distributed world/rank')
    global_batch = cfg['batch_size'] * world * cfg['accumulation']
    if cfg['method'] != 'fm' or cfg['freeze_encoders'] or cfg['overfit_diagnostic']:
        raise ValueError('This runner trains all FM parameters and defers reconstruction evaluation')
    torch.set_num_threads(cfg['cpu_threads'])
    device_index = local_device_index()
    torch.cuda.set_device(device_index)
    device = torch.device('cuda', device_index)
    if cfg['precision'] == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise ValueError('BF16 is unsupported on the selected CUDA device')
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dist.init_process_group('nccl', timeout=timedelta(minutes=10), device_id=device)
    print(json.dumps(dict(rank=rank, physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                          phase='nccl_ready', pid=os.getpid())), flush=True)
    try:
        hand = URDFHand(cfg['hand_spec']); hand_hash = sha256(cfg['hand_spec'])
        if hand_hash != sha256(Path(cfg['dataset_root'])/'hand/hand_spec.json'):
            raise ValueError('hand spec mismatch')
        identity_box = [None]
        if rank == 0:
            try:
                scale = cfg['model'].get('coord_scale_m', 0.2)
                if cfg.get('dataset_format') in ('packed', 'packed_v2'):
                    from DexGrasp.data.formal_corpus import verified_packed_identity
                    identity_box[0] = verified_packed_identity(cfg['dataset_root'], scale,
                        paired=cfg['dataset_format'] == 'packed_v2', official_test_root=cfg.get('official_test_root'))
                else:
                    audit_options = dict(dataset_format=cfg.get('dataset_format', 'data_v1'),
                                         official_test_root=cfg.get('official_test_root'))
                    identity_box[0] = (verified_identity(cfg['dataset_root'], scale, cfg['data_audit'], **audit_options)
                                       if cfg.get('data_audit') else audit_dataset(cfg['dataset_root'], scale,
                                                                                  **audit_options))
                identity_box[0]['hand_urdf_sha256'] = sha256(hand.urdf_path)
            except Exception as exc:
                identity_box[0] = {'audit_error': f'{type(exc).__name__}: {exc}'}
        dist.broadcast_object_list(identity_box, src=0)
        identity = identity_box[0]
        if 'audit_error' in identity:
            raise ValueError(identity['audit_error'])
        source, runtime = source_state(), runtime_identity()
        nccl_libraries = {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                          if '/libnccl.so' in line}
        # torch.cuda.nccl.version reports the version used to compile Torch.
        nccl_version = ctypes.c_int()
        if ctypes.CDLL(sorted(nccl_libraries)[0]).ncclGetVersion(ctypes.byref(nccl_version)) != 0:
            raise RuntimeError('Cannot query loaded NCCL version')
        runtime['nccl_runtime_version'] = nccl_version.value
        runtime['nccl_torch_build_version'] = tuple(torch.cuda.nccl.version())
        runtime['nccl_libraries'] = {path: sha256(path) for path in sorted(nccl_libraries)}
        runtime['nccl_environment'] = {key: os.environ.get(key) for key in
                                       ('NCCL_P2P_DISABLE', 'NCCL_CUMEM_HOST_ENABLE', 'NCCL_CUMEM_ENABLE')}
        mc = model_config(cfg, hand.spec)
        random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
        model = build_model(mc, 'fm').to(device)
        if cfg['initialization'] not in ('random', 'checkpoint', 'pretrained_weights', 'frozen_grasp'):
            raise ValueError('unsupported DDP initialization mode')
        initial_hash = (initialize_checkpoint(model, cfg['initial_checkpoint'], identity, hand_hash,
                                             pretrained=cfg['initialization'] == 'pretrained_weights')
                        if cfg['initialization'] in ('checkpoint', 'pretrained_weights', 'frozen_grasp') else None)
        # ME's batch norm wraps torch BatchNorm1d; recursive conversion synchronizes sparse feature statistics.
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        optimizer = make_optimizer(model, cfg, fused=True)
        start = 0
        start_sample = 0
        resumed = None
        recovery = None
        fork_checkpoint = resize_from or fork_from
        if resume or fork_checkpoint:
            resumed = torch.load(resume or fork_checkpoint, map_location='cpu', weights_only=False)
            saved = resumed['distributed']
            start = resumed['step']
            start_sample = saved.get('samples_consumed', start*saved['global_batch_size'])
            if fork_checkpoint:
                validate_recovery(resumed, cfg, identity, runtime, world, hand_hash, initial_hash,
                                  resize_batch=resize_from is not None)
                recovery = dict(parent_checkpoint=str(Path(fork_checkpoint).resolve()),
                                parent_sha256=sha256(fork_checkpoint), parent_step=start,
                                mode='resize_batch' if resize_from else 'numerical_repair',
                                parent_samples_consumed=start_sample,
                                parent_global_batch_size=saved['global_batch_size'],
                                parent_source=resumed['source'], parent_config=resumed['config'],
                                preserved=['model', 'optimizer', 'rank_rng', 'sampler_cursor', 'lr_schedule'])
            elif (resumed['config'] != cfg or resumed['data_identity'] != identity
                    or resumed['source']['source_sha256'] != source['source_sha256']
                    or resumed['runtime'] != runtime or resumed['initial_checkpoint_sha256'] != initial_hash
                    or resumed['distributed']['world_size'] != world):
                raise ValueError('DDP resume requires identical config/data/source/runtime/parent/world size')
            else:
                recovery = resumed.get('recovery')
            if tabletop_checks and resume:
                validate_cursor(saved, start, world, global_batch)
            model.load_state_dict(resumed['model']); optimizer.load_state_dict(resumed['optimizer'])
            if tabletop_checks and resume:
                validate_adamw(model, optimizer, start)
        if not start < cfg['max_steps'] or (stop_after is not None and not start < stop_after <= cfg['max_steps']):
            raise ValueError('invalid starting or stopping step')
        run_dir, ckpt_dir = Path(cfg['run_dir']), Path(cfg['checkpoint_dir'])
        if not resume and any(p.exists() and any(p.iterdir()) for p in (run_dir, ckpt_dir)):
            raise FileExistsError('Use new run/checkpoint directories')
        # Fixed recurrent depth uses identical hooks each iteration. Static DDP supports
        # shared parameters reached by both a reentrant backward and ordinary backward.
        static_loop = getattr(mc, 'core_repeats', 1) > 1 and cfg.get('checkpoint_transformer_blocks', 0) > 0
        failure_frames = [] if cfg.get('capture_failure_batch', False) else None
        ddp = DistributedDataParallel(FMLossModule(model, failure_frames), device_ids=[device_index], output_device=device_index,
                                      broadcast_buffers=False, gradient_as_bucket_view=True,
                                      bucket_cap_mb=cfg.get('ddp_bucket_mb', 25), find_unused_parameters=False, static_graph=static_loop)
        if cfg.get('bf16_gradient_buckets'):
            from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
            ddp.register_comm_hook(dist.group.WORLD, bf16_compress_hook)
        configure_execution(model, cfg)
        model.train()
        deferred_norms = []
        if cfg.get('deferred_sparse_bn'):
            from DexGrasp.models.backends import deferred_sparse_bn
            for encoder in model.feature_encoders():
                for norm in encoder.modules():
                    if isinstance(norm, nn.SyncBatchNorm):
                        if norm.momentum is None or not norm.track_running_stats:
                            raise ValueError('deferred sparse BN requires fixed momentum and running buffers')
                        norm.defer_sparse_moments = True
                        deferred_norms.append(norm)
        running_stats_plan = None
        if deferred_norms and cfg.get('async_sparse_bn_counts'):
            running_stats_plan = deferred_sparse_bn.RunningStatsPlan(deferred_norms)
        cache, loader, batches = None, None, None
        if cfg['data_loading'] == 'gpu_cache':
            cache = cache_training_data(cfg, model)
            sampler = GlobalBatchStream(len(cache['keypoints_gt']), cfg['batch_size'], world, rank, cfg['seed'],
                                        start_sample=start_sample)
        else:
            loader = streaming_loader(cfg, model, world, rank, start, stop_after or cfg['max_steps'], start_sample=start_sample)
            host_batches = host_prefetched_batches(loader) if cfg.get('host_prefetch') else loader
            batches = device_batches(host_batches, device, prefetch=cfg.get('cuda_prefetch', False))
        print(json.dumps(dict(rank=rank, phase='input_ready', data_loading=cfg['data_loading'])), flush=True)
        random.seed(cfg['seed']+rank*100003); np.random.seed(cfg['seed']+rank*100003); torch.manual_seed(cfg['seed']+rank*100003)
        if resumed is not None:
            restore_rng(resumed['distributed']['rank_rng'][rank])
            del resumed
        if rank == 0:
            run_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
            if not resume:
                provenance = dict(config=cfg, model_config=asdict(mc), source=source, runtime=runtime,
                                  data_identity=identity, hand_spec=hand.spec, initial_checkpoint_sha256=initial_hash,
                                  initialization=cfg['initialization'], trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                                  recovery=recovery,
                                  frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad), physical_success_evaluated=False,
                                  distributed=dict(world_size=world, backend='nccl', local_batch_size=cfg['batch_size'],
                                                   global_batch_size=global_batch, sync_batchnorm=True,
                                                   accumulation=cfg['accumulation'], gpu_input_cache=cache is not None,
                                                   cached_fps=cache is not None or cfg.get('observation_geometry', 'online') != 'online',
                                                   observation_geometry=cfg.get('observation_geometry', 'online'), gradient_as_bucket_view=True,
                                                   optimizer=cfg['optimizer'], fused_adamw=True, tf32=torch.backends.cuda.matmul.allow_tf32, precision=cfg['precision'],
                                                   sampler='global shuffled epoch stream; repeats only across epoch boundaries'),
                                  checkpoint_selection_metric='last_optimizer_step; generation evaluation deferred')
                if execution_profile is not None:
                    provenance['execution_profile'] = execution_profile
                provenance['initial_model_state_sha256'] = state_digest(model)
                (run_dir/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
        dist.barrier()
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        start_clock = time.monotonic(); segment_clock = start_clock; log_every = 10
        if rank == 0:
            (run_dir/f'wall_origin_{start:06d}.json').write_text(json.dumps(dict(wall_epoch_s=time.time(),step=start)))
        losses = torch.zeros((), device=device); segment_count = 0
        window_norm_max = torch.zeros((), device=device)
        mode_counts = torch.zeros(4, dtype=torch.long, device=device) if getattr(mc, 'optional_grasp_conditions', False) else None
        log = (run_dir/'metrics.jsonl').open('a') if rank == 0 else None
        audit = None
        if cfg.get('all_rank_update_audit'):
            from DexGrasp.train.update_audit import UpdateAudit
            audit = UpdateAudit(run_dir, rank, start, log_every, device)
        try:
            for step in range(start+1, cfg['max_steps']+1):
                if cfg.get('cudagraph_blocks'):
                    torch.compiler.cudagraph_mark_step_begin()
                learning_rates = apply_learning_rate(optimizer, cfg, step-1)
                optimizer.zero_grad(set_to_none=True)
                # Scene sparse topology varies each batch. Release unused CUDA cache
                # before native kernel-map allocation; live tensors/optimizer/RNG stay intact.
                if mc.use_scene:
                    torch.cuda.empty_cache()
                if failure_frames is not None:
                    failure_frames.clear()
                def stage_memory(phase):
                    if step <= start+3:
                        free, total = torch.cuda.mem_get_info()
                        value = dict(rank=rank,step=step,phase=phase,
                            allocated_GiB=torch.cuda.memory_allocated()/2**30,
                            reserved_GiB=torch.cuda.memory_reserved()/2**30,
                            peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                            peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                            device_free_GiB=free/2**30)
                        with (run_dir/f'memory-stages.rank{rank}.jsonl').open('a') as stream:
                            stream.write(json.dumps(value)+'\n')
                stage_memory('before_forward')
                step_loss = torch.zeros((), device=device)
                for micro in range(cfg['accumulation']):
                    cursor = (step-start-1)*cfg['accumulation']+micro
                    batch = (cached_batch(cache, sampler.indices(cursor)) if cache is not None
                             else next(batches))
                    if mode_counts is not None:
                        modes = draw_grasp_modes(batch['keypoints_gt'], cfg.get('grasp_condition_sampling', 'legacy'))
                        batch['condition']['grasp_condition_mode'] = modes
                        mode_counts += (modes[:, None] == torch.arange(4, device=device)).sum(0)
                    sync = nullcontext() if micro == cfg['accumulation']-1 else ddp.no_sync()
                    with sync:
                        with autocast(cfg, device):
                            loss = ddp(batch) / cfg['accumulation']
                        stage_memory('after_forward')
                        if deferred_norms:
                            moments = deferred_sparse_bn.begin(deferred_norms, running_stats_plan)
                        loss_scale = cfg.get('loss_scale', 1)
                        if loss_scale == 1:
                            loss.backward()
                        else:
                            (loss * loss_scale).backward()
                    if deferred_norms:
                        deferred_sparse_bn.finish(deferred_norms, moments, running_stats_plan)
                    stage_memory('after_backward')
                    step_loss += loss.detach().float()
                    # Sparse convolution contexts can still own tensors after backward.
                    del loss
                if loss_scale != 1:
                    grads = [p.grad for p in model.parameters() if p.grad is not None]
                    torch._foreach_mul_(grads, 1.0 / loss_scale)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=False)
                bad = (~torch.isfinite(norm)) | (~torch.isfinite(step_loss))
                if cfg.get('abort_grad_norm', 0):
                    bad = bad | (norm > cfg['abort_grad_norm'])
                missing = missing_gradients(model) if tabletop_checks else []
                if missing:
                    bad = torch.ones_like(bad)
                bad = bad.float()
                dist.all_reduce(bad, op=dist.ReduceOp.MAX)
                if bad.item():
                    per_rank = [None]*world
                    dist.all_gather_object(per_rank, dict(rank=rank, missing_gradients=missing, grad_norm=float(norm), loss=float(step_loss)))
                    failed = dict(step=step, grad_norm=float(norm), loss=float(step_loss), per_rank=per_rank,
                                optimizer_step_applied=False, threshold=cfg['abort_grad_norm'])
                    if audit is not None:
                        audit.publish(segment_count, step-1, optimizer, failed)
                    if rank == 0:
                        (run_dir/'numerical_failure.json').write_text(json.dumps(failed, indent=2)+'\n')
                    if failure_frames is not None:
                        try:
                            save_failure_capture(ckpt_dir/'diagnostics'/f'failed_{step:06d}', rank, model,
                                failure_frames, step, start_sample+(step-start-1)*global_batch, cfg['seed'])
                        except (OSError, RuntimeError) as exc:
                            print(f'rank {rank}: unable to save numerical failure capture: {exc}', flush=True)
                        dist.barrier()
                    raise FloatingPointError(f"invalid gradient/loss at {step}; optimizer step blocked")
                optimizer.step()
                if tabletop_checks and step == start + 1:
                    import spconv.constants
                    checked = validate_adamw(model, optimizer, step)
                    norms = [m for m in model.modules() if isinstance(m, nn.SyncBatchNorm)]
                    if (not norms or not all(getattr(m, 'nonempty_sparse', False) for m in norms)
                            or model.object_encoder.voxel_backend != 'spconv_fp32'
                            or spconv.constants.SPCONV_ALLOW_TF32 or torch.backends.cuda.matmul.allow_tf32):
                        raise RuntimeError('Tabletop sparse backend, TF32 or SyncBN mismatch')
                    first = [None]*world
                    dist.all_gather_object(first, dict(rank=rank, step=step, parameters=checked,
                        start_sample=start_sample, digest=state_digest(model), nonempty_sync_bn=len(norms),
                        loss_scale=loss_scale, spconv_tf32=spconv.constants.SPCONV_ALLOW_TF32,
                        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, loss=float(step_loss),
                        grad_norm=float(norm), gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
                    if rank == 0:
                        (run_dir/f'first_update_{step:06d}.json').write_text(json.dumps(first, indent=2))
                    if len({item['digest'] for item in first}) != 1:
                        raise RuntimeError('Tabletop first update disagrees across ranks')
                if mc.use_scene:
                    torch.cuda.empty_cache()
                stage_memory('after_optimizer')
                if audit is not None:
                    audit.record(segment_count, optimizer, norm, step_loss)
                window_norm_max = torch.maximum(window_norm_max, norm.detach())
                losses += step_loss; segment_count += 1
                checkpoint_due = step % cfg['save_every'] == 0 or step == cfg['max_steps'] or step == stop_after
                if step % log_every == 0 or checkpoint_due:
                    dist.all_reduce(losses, op=dist.ReduceOp.SUM)
                    torch.cuda.synchronize(); now = time.monotonic()
                    if audit is not None:
                        audit_metrics = audit.publish(segment_count, step, optimizer)
                    rank_memory = dict(rank=rank, step=step,
                        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                        peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
                    with (run_dir/f'memory.rank{rank}.jsonl').open('a') as memory_log:
                        memory_log.write(json.dumps(rank_memory)+'\n')
                    mean_loss = float(losses)/(world*segment_count)
                    if not np.isfinite(mean_loss):
                        raise FloatingPointError('nonfinite distributed training loss')
                    if mode_counts is not None:
                        dist.all_reduce(mode_counts)
                    if log is not None:
                        record = dict(step=step, loss=mean_loss, loss_window_steps=segment_count, lr=learning_rates['adamw'], learning_rates=learning_rates,
                                      grad_norm=float(norm), grad_norm_window_max=float(window_norm_max), seconds=now-start_clock,
                                      seconds_per_step=(now-segment_clock)/segment_count,
                                      global_batch_size=global_batch, world_size=world,
                                      samples_consumed=start_sample+(step-start)*global_batch,
                                      samples_per_second=global_batch*segment_count/(now-segment_clock))
                        if audit is not None:
                            record.update(audit_metrics)
                        if mode_counts is not None:
                            record['grasp_mode_counts'] = mode_counts.tolist()
                            record['grasp_condition_sampling'] = cfg.get('grasp_condition_sampling', 'legacy')
                        log.write(json.dumps(record, allow_nan=False)+'\n'); log.flush()
                    if mode_counts is not None:
                        mode_counts.zero_()
                    losses.zero_(); segment_count = 0; segment_clock = time.monotonic()
                    window_norm_max.zero_()
                if checkpoint_due:
                    states = [None]*world
                    dist.all_gather_object(states, rng_state())
                    if tabletop_checks:
                        validate_adamw(model, optimizer, step)
                    if tabletop_checks or step == stop_after or (audit is not None and step == cfg['max_steps']):
                        checks = [None]*world
                        dist.all_gather_object(checks, dict(rank=rank, digest=state_digest(model),
                            peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                            peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30))
                        if len({c['digest'] for c in checks}) != 1:
                            raise RuntimeError('DDP ranks disagree on trained model or BN buffers')
                        if rank == 0:
                            (run_dir/'rank_consistency.json').write_text(json.dumps(checks, indent=2)+'\n')
                    if rank == 0:
                        state = dict(schema=mc.checkpoint_schema, method='fm', step=step, config=cfg,
                                     model_config=asdict(mc), model=model.state_dict(), optimizer=optimizer.state_dict(),
                                     scheduler=dict(kind=cfg['lr_schedule'], completed_steps=step, learning_rates=learning_rates),
                                     source=source, data_identity=identity, hand_spec_sha256=hand_hash,
                                     teacher_sha256=None, best_val=None, validation_metric='deferred',
                                     checkpoint_selection_metric='last_optimizer_step',
                                     initial_checkpoint_sha256=initial_hash, runtime=runtime,
                                     recovery=recovery,
                                     torch_rng=states[0]['torch'], cuda_rng=[states[0]['cuda']],
                                     distributed=dict(world_size=world, rank_rng=states, sync_batchnorm=True,
                                                      sampler='global-epoch-stream-v1', global_batch_size=global_batch,
                                                      samples_consumed=start_sample+(step-start)*global_batch))
                        atomic_checkpoint(ckpt_dir/'last.pt', state)
                    dist.barrier()
                    segment_clock = time.monotonic()
                if step == stop_after:
                    break
        finally:
            if audit is not None:
                audit.close()
            if log is not None: log.close()
            if batches is not None:
                batches.close()
            if loader is not None:
                if cfg.get('host_prefetch'):
                    host_batches.close()
                loader.dataset.close()
        return dict(status='completed' if step == cfg['max_steps'] else 'paused', step=step,
                    world_size=world, local_batch_size=cfg['batch_size'], global_batch_size=global_batch)
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(prog='train_hpc.sh', description=__doc__)
    p.add_argument('--config', required=True); p.add_argument('--resume'); p.add_argument('--stop-after', type=int)
    p.add_argument('--fork-from', help='explicit numerical-repair fork retaining optimizer/RNG/cursor')
    p.add_argument('--resize-from', help='change per-rank batch at a checkpoint, preserving sample cursor and optimizer steps')
    from DexGrasp.train.execution_profiles import PROFILES
    p.add_argument('--execution-profile', choices=tuple(PROFILES), help='S12 execution settings')
    p.add_argument('--run-dir', type=Path, help='override the training log directory')
    p.add_argument('--checkpoint-dir', type=Path, help='override the recoverable weight directory')
    args = p.parse_args()
    cfg = load_config(args.config, execution_profile=args.execution_profile,
                      run_dir=args.run_dir, checkpoint_dir=args.checkpoint_dir)
    result = run(cfg, resume=args.resume, stop_after=args.stop_after, execution_profile=args.execution_profile,
                 fork_from=args.fork_from, resize_from=args.resize_from)
    if int(os.environ['RANK']) == 0:
        print(json.dumps(result, allow_nan=False), flush=True)
