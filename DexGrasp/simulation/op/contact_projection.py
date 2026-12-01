"""Project a decoded grasp onto the closest native contact template (experiment 9dcb160)."""
from pathlib import Path

import numpy as np
import torch
import warp as wp

from DexGrasp.simulation.data.obj_loader import ObjSampleDataset
from DexGrasp.simulation.util.warp_util import WarpCollisionEnv, get_closest_point


class ContactProjector:
    def __init__(self, host, family_names, config, joint_order, scene):
        names = [host._model.joint(j).name.removeprefix(host._cfg.hand_prefix)
                 for j in range(host._model.njnt) if 7 <= host._model.jnt_qposadr[j] < 29]
        order = [joint_order.index(name) for name in names]
        joints = [j for j in range(host._model.njnt) if 7 <= host._model.jnt_qposadr[j] < 29]
        joint_range = np.array([host._model.jnt_range[j] for j in joints])
        widths = joint_range[:, 1] - joint_range[:, 0]
        if np.any(widths <= 0):
            raise ValueError('finite positive joint ranges required')
        template_paths = [Path(config.init_tmpl_dir)/(family+'.npy') for family in family_names]
        if len(template_paths) != 35 or len(set(template_paths)) != 35:
            raise ValueError('all 35 original family annotations required')
        templates = [np.load(path, allow_pickle=True).item() for path in template_paths]
        local_contacts = []
        for template in templates:
            host.reset_qpos(np.asarray(template['grasp_qpos']).reshape(29))
            local_contacts.append(host.transform_cpn_w2b(template['hand_cbody'], template['hand_cpn_w']))
        sample = ObjSampleDataset(1, 1, scene['scene'], 1, 0.1)[0]
        collision = WarpCollisionEnv(torch.device('cpu'))
        collision.load(None, [sample['col_mesh']])
        self.host = host
        self.templates = templates
        self.local_contacts = local_contacts
        self.sample = sample
        self.mesh = collision
        self.widths = widths
        self.order = order
        self.scene = scene

    def project(self, grasp_pose, origin, rotation, scale):
        grasp = native_pose(grasp_pose, self.order)[0]
        distances = [np.mean(((np.asarray(t['grasp_qpos']).reshape(29)[7:]-grasp[7:])/self.widths)**2)
                     for t in self.templates]
        chosen = int(np.argmin(distances))
        annotation = self.templates[chosen]
        self.host.reset_qpos(grasp)
        contacts = self.host.transform_cpn_b2w(annotation['hand_cbody'], self.local_contacts[chosen])
        query = ((contacts[:, :3]-origin) @ rotation)/scale
        query = query.astype(np.float32)
        points = wp.zeros(len(query), dtype=wp.vec3, device='cpu')
        inward = wp.zeros_like(points)
        # The original autograd wrapper always selects a CUDA stream. This
        # CPU boundary uses its identical unmodified query kernel directly.
        wp.launch(get_closest_point, dim=len(query), inputs=[
            wp.array(query, dtype=wp.vec3, device='cpu'),
            wp.from_torch(self.mesh._col_mesh, dtype=wp.uint64), len(query)],
            outputs=[points, inward], device='cpu')
        points, inward = points.numpy(), inward.numpy()
        if not np.isfinite(points).all() or not np.allclose(np.linalg.norm(inward,axis=1),1,atol=1e-5):
            raise ValueError('original nearest-surface query failed')
        seed = dict(scene_path=self.scene['scene'], hand_name='sharpa_v2', tmpl_name=annotation['tmpl_name'],
                    hand_cbody=annotation['hand_cbody'], required_cbody=annotation['required_cbody'],
                    grasp_qpos=grasp[None], hand_cpn_w=contacts,
                    obj_cpn_w=np.column_stack(((points*scale) @ rotation.T+origin, -inward @ rotation.T)).astype(np.float32),
                    ext_wrench=self.sample['ext_wrench'], ext_center=self.sample['ext_center'],
                    n_evo=np.asarray(annotation['n_evo']).copy(), obj_pose=self.sample['pose_w2so'],
                    obj_scale=self.sample['obj_scale'])
        return seed, float(distances[chosen])

def native_pose(pose, order):
    import mujoco
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.asarray(pose['R']).reshape(9))
    return np.r_[pose['t'], quat, np.asarray(pose['q'])[order]][None].astype(np.float32)
