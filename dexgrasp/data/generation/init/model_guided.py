"""Frozen three-pose inference and IK for floating mesh scenes."""
from pathlib import Path
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation
from dexgrasp.geometry.direction import official_wrist_definition
from dexgrasp.geometry.hand import URDFHand
from dexgrasp.geometry.mesh import sample_surface
from dexgrasp.models.checkpoint import load_model
from dexgrasp.test.inference import predict
from dexgrasp.train.execution import configure_execution
from ..config import verify
from .candidate_ik import create_pool, decode_batch


class ModelGuidedInit:
    def __init__(self, config):
        self.config = config
        init = config['pipeline']['init']
        checkpoint = init['checkpoint']
        verify(checkpoint['path'], checkpoint['sha256'])
        self.model, state = load_model(checkpoint['path'], torch.device('cuda', torch.cuda.current_device()))
        if state['step'] != init['step'] or self.model.cfg.family != 'frozen_grasp_residual':
            raise ValueError('model family or step mismatch')
        if set(self.model.cfg.condition_keys) != {'object_points', 'grasp_direction_cmd'}:
            raise ValueError('Unexpected model condition keys')
        configure_execution(self.model, dict(state['config'], compile_transformer=False))
        self.model.eval()
        hand = config['assets']['hand']
        verify(hand['spec']['path'], hand['spec']['sha256'])
        self.hand = URDFHand(Path(hand['spec']['path']))
        verify(self.hand.urdf_path, hand['urdf_sha256'])
        self.hand.spec['direction_condition'] = official_wrist_definition(self.hand.spec)
        self.pool = create_pool(config['execution'].get('ik_processes_per_worker', 1), hand)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def __call__(self, scene, candidate_ids, directions, seeds, point_seed, projector):
        directions = np.asarray(directions, dtype=np.float32)
        if (len(set(candidate_ids)) != len(candidate_ids) or len(seeds) != len(candidate_ids)
                or directions.shape != (len(candidate_ids), 3)
                or not np.allclose(np.linalg.norm(directions, axis=1), 1, atol=1e-6)):
            raise ValueError('Expected unique candidate IDs and one unit direction and seed per candidate')
        verify(scene['scene'], scene['scene_sha256'])
        verify(scene['mesh'], scene['mesh_sha256'])
        raw = np.load(scene['scene'], allow_pickle=True).item()
        obj = raw['scene'][raw['task']['obj_name']]
        scale = np.asarray(obj['scale'])
        if not np.allclose(scale, scene['scale'], rtol=0, atol=1e-7) or not np.allclose(scale, scale.flat[0]):
            raise ValueError('The floating model template protocol requires the declared uniform scale')
        mesh = trimesh.load(scene['mesh'], force='mesh')
        points = sample_surface(np.asarray(mesh.vertices) * scale, mesh.faces, 1024, np.random.default_rng(point_seed))
        pose = np.asarray(obj['pose'])
        W = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
        origin = pose[:3]
        result, metadata = {}, {}
        batch = int(self.config['execution']['batch_size']['init_candidates'])
        if batch < 1:
            raise ValueError('init_candidates must be positive')
        for start in range(0, len(candidate_ids), batch):
            ids = candidate_ids[start:start+batch]
            cond = dict(object_points=np.repeat(points[None], len(ids), axis=0),
                        grasp_direction_cmd=directions[start:start+len(ids)])
            noise = torch.stack([torch.randn((3,21,3), generator=torch.Generator().manual_seed(int(s)))
                                 for s in seeds[start:start+len(ids)]])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                keys = predict(self.model, cond, candidates=1, steps=self.config['pipeline']['init']['sampler_steps'], noise=noise)
            if keys.shape != (len(ids), 1, 3, 21, 3):
                raise ValueError(f'Unexpected model output shape {keys.shape}')
            decoded = decode_batch(self.pool, ids, keys[:, 0].float().cpu().numpy(),
                                   directions[start:start+len(ids)], W, origin)
            for cid, row, grasp_pose in decoded:
                metadata[cid] = row
                if grasp_pose is None:
                    continue
                try:
                    seed, distance = projector.project(grasp_pose, origin, W, scale)
                    result[cid] = seed
                    row.update(status='VALID', family=str(seed['tmpl_name']), normalized_joint_distance=distance)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                    row.update(status='UNKNOWN', reason=str(error))
        return result, metadata
