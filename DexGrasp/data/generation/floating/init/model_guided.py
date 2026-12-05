"""Frozen three-pose inference and IK for floating mesh scenes."""
from pathlib import Path
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation
from DexGrasp.geometry.direction import official_wrist_definition
from DexGrasp.geometry.hand import URDFHand
from DexGrasp.geometry.mesh import sample_surface
from DexGrasp.models.checkpoint import load_model
from DexGrasp.inference.predict import predict
from DexGrasp.models.registry import configure_execution
from ..timing import stage
from ..config import verify
from .candidate_ik import create_pool, decode_batch


def load_init_model(init, device):
    checkpoint = init['checkpoint']
    verify(checkpoint['path'], checkpoint['sha256'])
    model, state = load_model(checkpoint['path'], device)
    expected_family = init.get('model_family', 'frozen_grasp_residual')
    cfg = model.cfg
    if state['step'] != init['step'] or cfg.family != expected_family:
        raise ValueError('Model family or checkpoint step differs from the init recipe')
    if cfg.family == 'keypoint_flow':
        if model.method != 'fm' or cfg.target != 'absolute' or cfg.coord_scale_m != 0.2:
            raise ValueError('Three-pose keypoint flow requires absolute FM targets at a 0.2 m scale')
    elif cfg.family != 'frozen_grasp_residual':
        raise ValueError(f'Unsupported model-guided init family: {cfg.family}')
    expected = {'object_points','grasp_direction_cmd'}
    if init.get('input_environment', 'floating') == 'tabletop':
        expected.update(('scene_points','scene_mask'))
        if 'h32' in cfg.condition_keys:
            depth = init.get('h32_m')
            if not isinstance(depth,(int,float)) or not np.isfinite(depth):
                raise ValueError('depth-conditioned Tabletop checkpoint requires an explicit metric h32_m')
            expected.add('h32')
    if cfg.state_shape != (3, 21, 3) or set(cfg.condition_keys) != expected:
        raise ValueError('Expected three 21-keypoint poses conditioned on the object and direction')
    configure_execution(model, dict(state['config'], compile_transformer=False))
    return model.eval()


class ModelGuidedInit:
    @stage("model_and_pool_setup")
    def __init__(self, config):
        self.config = config
        init = config['pipeline']['init']
        self.model = load_init_model(init, torch.device('cuda', torch.cuda.current_device()))
        hand = config['assets']['hand']
        verify(hand['spec']['path'], hand['spec']['sha256'])
        self.hand = URDFHand(Path(hand['spec']['path']))
        verify(self.hand.urdf_path, hand['urdf_sha256'])
        self.hand.spec['direction_condition'] = official_wrist_definition(self.hand.spec)
        self.pool = create_pool(config['execution'].get('ik_processes_per_worker', 1), hand)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    @stage("init_ik_project")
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
        target = (np.asarray(mesh.vertices) * scale, mesh.faces)
        rng = np.random.default_rng(point_seed)
        pose = np.asarray(obj['pose'])
        W = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
        origin = pose[:3]
        init = self.config['pipeline']['init']
        if init.get('input_environment', 'floating') == 'tabletop':
            from ...tabletop.scenes import observation
            cloud = observation(target, raw, origin, W, init['table_patch_half_width_m'], rng)
            if 'h32' in self.model.cfg.condition_keys:
                cloud['h32'] = np.array([init['h32_m']], dtype=np.float32)
        else:
            cloud = dict(object_points=sample_surface(*target, 1024, rng))
        result, metadata = {}, {}
        batch_limit = int(self.config['execution']['batch_size']['init_candidates'])
        if batch_limit < 1:
            raise ValueError('init_candidates must be positive')
        for start in range(0, len(candidate_ids), batch_limit):
            batch = slice(start, start + batch_limit)
            ids = candidate_ids[batch]
            batch_directions = directions[batch]
            cond = {key:np.repeat(value[None], len(ids), axis=0) for key,value in cloud.items()}
            cond['grasp_direction_cmd'] = batch_directions
            noise = torch.stack([torch.randn((3,21,3), generator=torch.Generator().manual_seed(int(s)))
                                 for s in seeds[batch]])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                keys = predict(self.model, cond, candidates=1, steps=self.config['pipeline']['init']['sampler_steps'], noise=noise)
            if keys.shape != (len(ids), 1, 3, 21, 3):
                raise ValueError(f'Unexpected model output shape {keys.shape}')
            keypoints = keys[:, 0].float().cpu().numpy()
            decoded = decode_batch(self.pool, ids, keypoints,
                                   batch_directions, W, origin,
                                   admission_policy=self.config['pipeline']['init'].get('admission_policy'))
            for index, (cid, row, grasp_pose) in enumerate(decoded):
                metadata[cid] = row
                if 'official_pose_index' in scene:
                    row['command_wrist_z_world'] = (W @ batch_directions[index]).tolist()
                    row['actual_wrist_z_world'] = None if grasp_pose is None else np.asarray(grasp_pose['R'])[:,2].tolist()
                if grasp_pose is None:
                    if row['status'] == 'UNKNOWN':
                        from ..recovery import pack
                        row['replay_keypoints'] = pack(keypoints[index])
                    continue
                try:
                    seed, distance = projector.project(grasp_pose, origin, W, scale)
                    result[cid] = seed
                    row.update(status='VALID', family=str(seed['tmpl_name']), normalized_joint_distance=distance)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                    from ..recovery import pack
                    row.update(status='UNKNOWN', reason=str(error), replay_keypoints=pack(keypoints[index]))
        return result, metadata
