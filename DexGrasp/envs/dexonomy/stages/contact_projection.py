"""Project a decoded grasp onto the closest native contact template (experiment 9dcb160)."""
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

from DexGrasp.envs.dexonomy.assets.obj_loader import ObjSampleDataset
from DexGrasp.envs.dexonomy.util.np_util import np_array32, np_inv_transform_points, np_transform_points
from DexGrasp.envs.dexonomy.util.warp_util import WarpCollisionEnv, get_closest_point


def _file_version(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=35)
def _template_bytes(path, version):
    with path.open('rb') as stream:
        payload = stream.read()
        if _file_version(os.fstat(stream.fileno())) != version:
            return None
    return payload


def _read_template(path):
    # Cache only the source bytes. Every scene owns the mutable annotation in its seeds.
    payload = _template_bytes(path, _file_version(path.stat()))
    # An atomic replacement between stat and open can be read from its new path.
    source = path if payload is None else BytesIO(payload)
    return np.load(source, allow_pickle=True).item()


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
        templates = [_read_template(path) for path in template_paths]
        self.host = host
        # Only body transforms are needed. Refinement owns the host data and model keyframes.
        self._data = mujoco.MjData(self.host._model)
        self._data.qpos[29:] = host._obj_init_qpos
        self._body_ids = [[self.host._model.body(host._cfg.hand_prefix + name).id
                           for name in template['hand_cbody']] for template in templates]
        self._joints = [np.asarray(t['grasp_qpos']).reshape(29)[7:] for t in templates]
        self._joint_matrix = None
        if all(row.dtype == self._joints[0].dtype for row in self._joints):
            self._joint_matrix = np.stack(self._joints)
        local_contacts = []
        for template, body_ids in zip(templates, self._body_ids):
            self._place_hand(np.asarray(template['grasp_qpos']).reshape(29))
            local_contacts.append(self._transform_contacts(body_ids, template['hand_cpn_w'], np_inv_transform_points))
        sample = ObjSampleDataset(1, 1, scene['scene'], 1, 0.1)[0]
        collision = WarpCollisionEnv(torch.device('cpu'))
        collision.load(None, [sample['col_mesh']])
        self.templates = templates
        self.local_contacts = local_contacts
        self.sample = sample
        self.mesh = collision
        self.widths = widths
        self.order = order
        self.scene = scene

    def _place_hand(self, grasp):
        self._data.qpos[:29] = grasp
        if self.host._model.nmocap:
            self._data.mocap_pos[:] = grasp[:3]
            self._data.mocap_quat[:] = grasp[3:7]
        mujoco.mj_kinematics(self.host._model, self._data)

    def _transform_contacts(self, body_ids, contacts, transform):
        return np_array32([
            transform(contact, self._data.xmat[body].reshape(3, 3), self._data.xpos[body])
            for body, contact in zip(body_ids, contacts)
        ])

    def project(self, grasp_pose, origin, rotation, scale):
        grasp = native_pose(grasp_pose, self.order)[0]
        if self._joint_matrix is None:
            # Mixed template dtypes require each subtraction at its original precision.
            distances = [np.mean(((row - grasp[7:]) / self.widths)**2) for row in self._joints]
        else:
            distances = np.mean(((self._joint_matrix - grasp[7:]) / self.widths)**2, axis=1)
        chosen = int(np.argmin(distances))
        annotation = self.templates[chosen]
        self._place_hand(grasp)
        contacts = self._transform_contacts(self._body_ids[chosen], self.local_contacts[chosen], np_transform_points)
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
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.asarray(pose['R']).reshape(9))
    return np.r_[pose['t'], quat, np.asarray(pose['q'])[order]][None].astype(np.float32)
