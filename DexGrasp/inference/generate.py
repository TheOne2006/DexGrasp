"""Stream sampled world-frame keypoints and their provenance to HDF5."""
from dataclasses import asdict
import json
from pathlib import Path
import time
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from DexGrasp.geometry.frames import STAGE_ORDER, world_keypoints
from DexGrasp.data.hdf5 import hdf5_dataset
from DexGrasp.data.audit import audit_dataset
from DexGrasp.artifacts import sha256, new_output
from DexGrasp.geometry.hand import URDFHand
from DexGrasp.models.checkpoint import load_model
from DexGrasp.models.registry import model_branch
from DexGrasp.inference.sampling import sample_model
from DexGrasp.data.device import move_batch


def generate(checkpoint, dataset_root, output, *, split='test', steps=None, candidates=8,
             batch_size=8, device='cpu', seed=0, palm_gap_m=None, direction=None,
             encoder_factory=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    device = torch.device(device)
    model, state = load_model(checkpoint, device, encoder_factory=encoder_factory)
    data_version = state['data_identity'].get('schema_version', 1)
    dataset_format = 'data_v2' if data_version == 2 else 'data_v1'
    paired = dataset_format == 'data_v2'
    three_stage = paired and getattr(model.cfg, 'target', 'absolute') != 'grasp'
    variant = getattr(model.cfg, 'variant', model.cfg.family)
    identity = audit_dataset(dataset_root, model.cfg.coord_scale_m, deep=True, dataset_format=dataset_format,
                             official_test_root=state.get('config', {}).get('official_test_root'))
    hand = URDFHand(Path(dataset_root)/'hand/hand_spec.json')
    identity['hand_urdf_sha256'] = sha256(hand.urdf_path)
    if state['data_identity'] != identity:
        raise ValueError('checkpoint and dataset identity differ')
    steps = model_branch(model.cfg.family).default_steps[model.method] if steps is None else steps
    if batch_size < 1 or candidates < 1 or steps < 1:
        raise ValueError('positive batch size, candidates and steps required')
    if palm_gap_m is not None and (not np.isfinite(palm_gap_m) or palm_gap_m < 0):
        raise ValueError('palm_gap_m must be finite and nonnegative')
    if direction is not None:
        direction = np.asarray(direction, dtype=np.float32)
        if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-8:
            raise ValueError('direction override must be a finite nonzero 3-vector')
        direction = direction/np.linalg.norm(direction)
    dataset_type = hdf5_dataset(dataset_format)
    # Evaluation also exports direction and depth labels for unconditioned ablations.
    keys = tuple(dict.fromkeys((*dataset_type.default_conditions, *model.cfg.condition_keys)))
    dataset = dataset_type(dataset_root, split, model.cfg.coord_scale_m, condition_keys=keys,
                           environment_only=getattr(model.cfg, 'optional_environment', False))
    depth_key = dataset.depth_key
    use_depth = depth_key in model.cfg.condition_keys
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        pin_memory=device.type == 'cuda', generator=torch.Generator().manual_seed(seed))
    torch.manual_seed(seed)
    nfe = steps
    if model.cfg.family == 'frozen_grasp_residual':
        nfe = model.cfg.grasp_steps + 1 + 2*steps
    total_seconds = 0.
    try:
        with new_output(output) as temporary, h5py.File(temporary, 'w') as f:
            count = len(dataset)
            f.attrs.update(schema='dexgrasp-samples-v2' if paired else 'dexgrasp-samples-v1', method=model.method, split=split,
                           model_family=model.cfg.family,
                           model_variant=variant, palm_gap_conditioned=use_depth,
                           scene_conditioned='scene_points' in model.cfg.condition_keys,
                           direction_conditioned='grasp_direction_cmd' in model.cfg.condition_keys,
                           checkpoint_sha256=sha256(checkpoint), dataset_root=str(Path(dataset_root).resolve()),
                           hand_spec_sha256=state['hand_spec_sha256'], hand_urdf_sha256=identity['hand_urdf_sha256'],
                           steps=steps, candidates=candidates, seed=seed, nfe_per_candidate=nfe,
                           physical_success_evaluated=False)
            if model.cfg.family == 'frozen_grasp_residual':
                f.attrs.update(grasp_steps=model.cfg.grasp_steps, endpoint_feature_calls=1, steps_per_residual_head=steps)
            f.attrs['condition_override'] = json.dumps(dict(palm_gap_m=palm_gap_m,
                                        direction=None if direction is None else direction.tolist()))
            depth_field = 'h32_cmd' if paired else 'h'
            if paired:
                order = STAGE_ORDER if three_stage else ('grasp',)
                f.attrs['stage_order'] = json.dumps(order)
                f.attrs['target'] = getattr(model.cfg, 'target', 'absolute')
                if hasattr(model.cfg, 'block_conditions'):
                    f.attrs['conditioning'] = json.dumps([asdict(block) for block in model.cfg.block_conditions])
                f.create_dataset('h32_gt', shape=(count, 1), dtype=np.float32)
            if use_depth or not paired:
                f.create_dataset(depth_field, shape=(count, 1), dtype=np.float32, chunks=True)
            pose_shape = (len(STAGE_ORDER), 21, 3) if three_stage else (21, 3)
            for key, shape in [('K', (count, candidates, *pose_shape)), ('d', (count, 3))]:
                f.create_dataset(key, shape=shape, dtype=np.float32, chunks=True)
            for key in ('scene_id', 'view_id', 'object_id', 'grasp_id'):
                f.create_dataset(key, shape=(count,), dtype=h5py.string_dtype('utf-8'))
            cursor = 0
            for raw in loader:
                if palm_gap_m is not None and (use_depth or not paired):
                    raw['condition'][depth_key] = torch.full_like(raw['condition'][depth_key], palm_gap_m)
                if direction is not None:
                    raw['condition']['grasp_direction_cmd'] = torch.from_numpy(direction).expand(len(raw['keypoints_gt']), -1)
                model_batch = {**raw, 'condition': {k: raw['condition'][k] for k in model.cfg.condition_keys}}
                batch = move_batch(model_batch, device)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                started = time.perf_counter()
                generated = sample_model(model, batch['condition'], steps=steps, candidates=candidates)
                n = len(batch['keypoints_gt'])
                if generated.shape != (n * candidates, *pose_shape):
                    raise ValueError('sampler returned incompatible candidate count or keypoint dimensions')
                world = world_keypoints(generated, batch['metadata']['center_m'], model.cfg.coord_scale_m, candidates)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                total_seconds += time.perf_counter()-started
                f['K'][cursor:cursor+n] = world.cpu().numpy()
                f['d'][cursor:cursor+n] = raw['condition']['grasp_direction_cmd'].numpy()
                if depth_field in f:
                    f[depth_field][cursor:cursor+n] = raw['condition'][depth_key].numpy()
                if paired:
                    f['h32_gt'][cursor:cursor+n] = raw['h32'].numpy()
                for key in ('scene_id', 'view_id', 'object_id', 'grasp_id'):
                    f[key][cursor:cursor+n] = raw['metadata'][key]
                cursor += n
            f.attrs['encoding_and_generation_seconds'] = total_seconds
    finally:
        dataset.close()
    return dict(output=str(output), method=model.method, model_variant=variant,
                samples=len(dataset), candidates=candidates,
                nfe_per_candidate=nfe, encoding_and_generation_seconds=total_seconds,
                note='Timing excludes SVD/IK, collision checks and physics; physical success is unmeasured.')
