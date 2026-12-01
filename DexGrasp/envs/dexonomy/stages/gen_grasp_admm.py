"""Mesh projections from Dexonomy's GraspADMM implementation. See licenses/sources.json."""

from typing import List

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R
import torch
import trimesh

from DexGrasp.envs.dexonomy.physics import MuJoCo_OptEnv
from DexGrasp.envs.dexonomy.util.file_util import load_scene_cfg


def load_obj_trimesh(data: dict, legacy_api=False):
    if legacy_api:
        scene_cfg = data["scene_cfg"]["scene"]
    else:
        scene_cfg = load_scene_cfg(data["scene_path"])["scene"]
    assert len(scene_cfg) == 1, "Only single object is supported now."
    obj_name, obj_cfg = list(scene_cfg.items())[0]
    assert obj_cfg['type'] == 'rigid_object', "Only rigid object is supported now"
    obj_mesh_tri = trimesh.load_mesh(obj_cfg['file_path'])
    # scale and translate
    obj_mesh_tri.apply_scale(obj_cfg['scale'])
    obj_tran = obj_cfg['pose'][:3]
    obj_rot = obj_cfg['pose'][3:]
    obj_rot = R.from_quat([obj_rot[1], obj_rot[2], obj_rot[3], obj_rot[0]]).as_matrix()
    obj_homo = np.eye(4)
    obj_homo[:3, :3] = obj_rot
    obj_homo[:3, 3] = obj_tran
    obj_mesh_tri.apply_transform(obj_homo)

    vertices = torch.tensor(obj_mesh_tri.vertices)
    normals = torch.tensor(obj_mesh_tri.vertex_normals)
    faces = torch.LongTensor(obj_mesh_tri.faces)

    return obj_mesh_tri, vertices, normals, faces


def get_closest_triangles(mesh: trimesh.Trimesh,
                          points: np.ndarray,
                          vertices: torch.Tensor = None,
                          normals: torch.Tensor = None,
                          faces: torch.LongTensor = None
                          ):
    closest, dist, tri_ids = trimesh.proximity.closest_point(mesh, points)
    if vertices is None:
        return closest, dist

    tri_vert = vertices[faces[tri_ids]]
    tri_norm = normals[faces[tri_ids]]

    return closest, dist, tri_vert, tri_norm


def point_to_triangle_simple(points, triangles, normals=None, eps=1e-20):
    # Extract vertices
    A, B, C = triangles.unbind(dim=1)  # each (N, 3)
    NA, NB, NC = None, None, None
    if normals is not None:
        NA, NB, NC = normals.unbind(dim=1)  # each (N, 3)

    # Compute edges
    AB = B - A
    AC = C - A
    BC = C - B

    # Vector from A to point
    AP = points - A

    # Compute barycentric coordinates
    dot00 = torch.sum(AB * AB, dim=1)
    dot01 = torch.sum(AB * AC, dim=1)
    dot02 = torch.sum(AB * AP, dim=1)
    dot11 = torch.sum(AC * AC, dim=1)
    dot12 = torch.sum(AC * AP, dim=1)

    inv_denom = 1.0 / (dot00 * dot11 - dot01 * dot01 + eps)
    u = (dot11 * dot02 - dot01 * dot12) * inv_denom
    v = (dot00 * dot12 - dot01 * dot02) * inv_denom

    proj = A + u.unsqueeze(1) * AB + v.unsqueeze(1) * AC
    distance = torch.norm(points - proj, dim=-1, keepdim=True)

    if normals is not None:
        normals_intp = (1 - u - v).unsqueeze(1) * NA \
          + u.unsqueeze(1) * NB + v.unsqueeze(1) * NC
        normals_intp = normals_intp / (torch.norm(normals_intp, dim=1, keepdim=True) + eps)
        return distance, proj, normals_intp
    else:
        return distance, proj


def create_hand_trimesh(
    env: MuJoCo_OptEnv
):
    meshes = []
    for geom_id in range(env._model.ngeom):
        geom_type = env._model.geom_type[geom_id]
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = env._model.geom_dataid[geom_id]
            vertex_start = env._model.mesh_vertadr[mesh_id]
            vertex_num   = env._model.mesh_vertnum[mesh_id]
            face_start   = env._model.mesh_faceadr[mesh_id]
            face_num     = env._model.mesh_facenum[mesh_id]
            vertices = env._model.mesh_vert[vertex_start : vertex_start + vertex_num]
            faces = env._model.mesh_face[face_start : face_start + face_num]
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
            meshes.append(mesh)
        else:
            meshes.append(None)
    return meshes


def project_to_hand(
  pts: np.ndarray, # (N, 3)
  hand_cbody: List[str], # (N,)
  env: MuJoCo_OptEnv,
  meshes: List[trimesh.Trimesh],
  proxyes: List[trimesh.proximity.ProximityQuery],
  geom_filter: str = "all"
  ):
    q_world = np.zeros_like(pts)
    q_body = np.zeros_like(pts)
    for i in range(pts.shape[0]):
        body_id = env._model.body(env._cfg.hand_prefix + hand_cbody[i]).id
        b_r = env._data.xmat[body_id].reshape(3, 3)
        b_t = env._data.xpos[body_id]
        geom_ids = np.where(env._model.geom_bodyid == body_id)[0]
        if geom_ids.size == 0:
            raise RuntimeError(f"Body '{hand_cbody}' has no geoms")
        for g in geom_ids:
            is_visual = (env._model.geom_contype[g] == 0) and (env._model.geom_conaffinity[g] == 0)
            if geom_filter == "visual" and not is_visual:
                continue
            if geom_filter == "collision" and is_visual:
                continue
            g_id = g
            break
        else:
            raise RuntimeError("No geom left after filter")

        g_r = R.from_quat(env._model.geom_quat[g_id], scalar_first=True).as_matrix().reshape(3, 3)
        g_t = env._model.geom_pos[g_id]

        g_t = b_t + b_r @ g_t
        g_r = b_r @ g_r

        g_type = env._model.geom_type[g_id]
        g_size = env._model.geom_size[g_id]

        p_local = (pts[i] - g_t) @ g_r
        p_local = p_local.reshape(1, 3)
        if g_type == mujoco.mjtGeom.mjGEOM_BOX:
            h = g_size[:3]
            q_local = np.clip(p_local, -h, h)
            d = np.maximum(h - np.abs(q_local), 0.)
            k = np.argmin(d, axis=-1, keepdims=True) # which axis to project (N, 1)
            s = np.sign(np.take_along_axis(q_local, k, -1)) \
              * np.take_along_axis(h[None,...], k, -1) # project to +h/-h (N, 1)
            np.put_along_axis(q_local, k, s, -1)
            # n_local = np.zeros_like(q_local)
            # np.put_along_axis(n_local, k, np.sign(s), -1)
            # TODO: corner case
        elif g_type == mujoco.mjtGeom.mjGEOM_SPHERE:
            r = g_size[0]
            d = np.linalg.norm(p_local, axis=-1, keepdims=True)
            q_local = p_local * (r / (d + 1e-9))
            # n_local = p_local / (d + 1e-9)
        elif g_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            r, h = g_size[0], g_size[1]
            xy = p_local[:, :2]
            z = p_local[:, 2:3]
            dxy = np.linalg.norm(xy, axis=-1, keepdims=True)
            z_clipped = np.clip(z, -h, h)
            xy_clipped = np.where(dxy > r, xy / (dxy + 1e-9) * r, xy)
            q_local = np.concatenate([xy_clipped, z_clipped], axis=-1)
            dist_to_side = np.maximum(r - dxy, 0)
            dist_to_cap = np.maximum(h - np.abs(z), 0)
            dists = np.concatenate([dist_to_side, dist_to_cap], axis=-1)
            k = np.argmin(dists, axis=-1, keepdims=True) # 0: side, 1: cap
            cap_proj_z = np.sign(z) * h
            side_proj_xy = xy / (dxy + 1e-9) * r
            final_xy = np.where(k == 0, side_proj_xy, xy_clipped)
            final_z = np.where(k == 1, cap_proj_z, z_clipped)
            q_local = np.concatenate([final_xy, final_z], axis=-1)
        elif g_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            r, h = g_size[0], g_size[1]
            xy = p_local[:, :2]
            z = p_local[:, 2]
            to_side = np.abs(z) <= h
            # if to side
            dxy = np.linalg.norm(xy, axis=-1)
            xy_side = xy / (dxy + 1e-9)[...,None] * r
            q_side = np.concatenate([xy_side, z[...,None]], axis=-1)
            # if to cap
            z_clipped = np.clip(z, -h, h)
            dcap = np.sqrt((z - z_clipped)**2 + dxy**2)
            xy_cap = xy / (dcap[...,None] + 1e-9) * r
            z_cap = (z - z_clipped) / (dcap + 1e-9) * r + z_clipped
            q_cap = np.concatenate([xy_cap, z_cap[...,None]], axis=-1)
            q_local = np.where(to_side[..., None], q_side, q_cap)
        elif g_type == mujoco.mjtGeom.mjGEOM_MESH:
            # mesh = meshes[g_id]
            # q_local, dist, _ = trimesh.proximity.closest_point(mesh, p_local)
            proxy = proxyes[g_id]
            q_local, dist, _ = proxy.on_surface(p_local)
        else:
            raise NotImplementedError(f"geom type {g_type} not supported yet")

        q_world[i] = (q_local @ g_r.T + g_t).reshape(3)
        q_body[i] = ((q_world[i] - b_t) @ b_r).reshape(3)
    return q_world, q_body
