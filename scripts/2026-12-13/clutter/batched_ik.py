"""Batched rigid palm registration + projected damped Gauss-Newton for the calibrated Sharpa tree."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from DexGrasp.geometry.hand import URDFHand


class SharpaIK:
    def __init__(self, spec, device):
        self.device = device
        self.hand = h = URDFHand(spec)
        self.f = lambda a: torch.as_tensor(np.asarray(a), device=device, dtype=torch.float32)
        self.i = lambda a: torch.as_tensor(np.asarray(a), device=device, dtype=torch.long)
        self.lower, self.upper = self.f(h.lower), self.f(h.upper)
        self.anchor = self.i(h.palm_indices)
        self.palm = self.f(h.palm_template)
        self.frame = self.f(h.spec["official_from_grasp_rotation"])
        # URDFHand stores a breadth-first list. Compute the children at a given depth together.
        names = {h.spec["root_link"]: 0}
        depth = [0]
        par = []
        axes = []
        qid = []
        origins = []
        active = np.empty(22, dtype=int)
        for pa, child, A, axis, kind, j in h.edges:
            assert kind in ("fixed", "revolute")
            names[child] = len(names)
            par.append(names[pa])
            depth.append(depth[names[pa]] + 1)
            axes.append(axis if j is not None else np.zeros(3))
            qid.append(0 if j is None else j)
            origins.append(A)
            if j is not None:
                active[j] = names[child]
        self.layers = []
        for d in range(1, max(depth) + 1):
            take = np.where(np.array(depth[1:]) == d)[0]
            self.layers.append((self.i(np.array(par)[take]), slice(int(take[0]), int(take[-1] + 1))))
        self.active = self.i(active)
        self.axes = self.f(axes)
        self.qid = self.i(qid)
        x, y, z = self.axes.T
        zero = torch.zeros_like(x)
        self.K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], 1).reshape(-1, 3, 3)
        self.K2 = self.K @ self.K
        self.origin = self.f(origins)
        self.eye3 = torch.eye(3, device=device)
        self.eye22 = torch.eye(22, device=device)
        self.link = self.i([names[k["link"]] for k in h.spec["keypoints"]])
        self.pos = self.f([k["local_xyz_m"] for k in h.spec["keypoints"]])
        self.jpi, self.jji = self.i(h.jac_points), self.i(h.jac_joints)
        self.axis = self.f([axes[k - 1] for k in active])

    def fk(self, q, jac=False):
        angle = q[:, self.qid, None, None]
        rot = self.eye3 + angle.sin() * self.K + (1.0 - angle.cos()) * self.K2
        m = self.origin.expand(len(q), -1, 4, 4).clone()
        m[:, :, :3, :3] = self.origin[:, :3, :3] @ rot
        frames = torch.eye(4, device=self.device).expand(len(q), 1, 4, 4)
        for parent, take in self.layers:
            frames = torch.cat((frames, frames[:, parent] @ m[:, take]), 1)
        H = frames[:, self.link, :3, :]
        P = H[:, :, :, 3] + (H[:, :, :, :3] @ self.pos[..., None]).squeeze(-1)
        if not jac:
            return P
        F = frames[:, self.active, :3, :]
        axes = (F[..., :3] @ self.axis[..., None]).squeeze(-1)
        derivatives = torch.linalg.cross(axes[:, self.jji], P[:, self.jpi] - F[:, self.jji, :, 3])
        J = q.new_zeros(len(q), 21, 22, 3)
        J[:, self.jpi, self.jji] = derivatives
        return P, J.transpose(2, 3).reshape(len(q), 63, 22)

    @torch.no_grad()
    def solve(self, keypoints, iterations=16):
        k = keypoints.reshape(-1, 21, 3).float()
        mean = self.palm.mean(0)
        obs = k[:, self.anchor]
        center = obs.mean(1)
        u, _, vh = torch.linalg.svd((self.palm - mean).T @ (obs - center[:, None]))
        V = vh.transpose(1, 2).contiguous()
        V[:, :, 2] *= torch.det(V @ u.transpose(1, 2)).sign().unsqueeze(1)
        R = V @ u.transpose(1, 2)
        t = center - (R @ mean)
        target = (k - t[:, None]) @ R
        q = ((self.lower + self.upper) / 2).expand(len(k), 22).clone()
        damping = q.new_full((len(k), 1, 1), 0.00004)
        for _ in range(iterations):
            pts, J = self.fk(q, True)
            e = (target - pts).reshape(len(q), 63, 1)
            jt = J.transpose(1, 2)
            dq, info = torch.linalg.solve_ex(jt @ J + self.eye22 * damping, jt @ e)
            trial = (q + dq.squeeze(-1).clamp(-0.65, 0.65)).clamp(self.lower, self.upper)
            accept = ((self.fk(trial) - target).square().sum((1, 2)) < e.square().sum((1, 2))) & (
                info == 0
            )
            q = torch.where(accept[:, None], trial, q)
            damping = (damping * torch.where(accept, 0.52, 5.0)[:, None, None]).clamp(2e-7, 0.03)
        fit = self.fk(q) @ R.transpose(1, 2) + t[:, None]
        e = (fit - k).norm(dim=-1)
        diag = torch.stack(
            [e.square().mean(1).sqrt(), e.amax(1), e[:, self.anchor].square().mean(1).sqrt()], 1
        )
        wrist = (R @ self.frame.T).cpu().numpy()
        quat = Rotation.from_matrix(wrist).as_quat(scalar_first=True)
        ctrl = np.column_stack([t.cpu().numpy(), quat, q.cpu().numpy()]).astype("f4")
        return (
            ctrl.reshape(-1, 3, 29),
            fit.cpu().numpy().reshape(-1, 3, 21, 3),
            diag.cpu().numpy().reshape(-1, 3, 3),
        )

    def check(self):
        h = self.hand
        rng = np.random.default_rng(10013)
        q = rng.uniform(h.lower, h.upper, size=(12, 22))
        with torch.no_grad():
            p, J = self.fk(self.f(q), True)
        a, b = zip(*(h.fk(x, jacobian=True) for x in q))
        e = float(np.max(abs(p.cpu().numpy() - a)))
        j = float(np.max(abs(J.cpu().numpy() - np.reshape(b, (len(q), 63, 22)))))
        if max(e, j) > 2e-6:
            raise ValueError(("kinematics mismatch", e, j))
        return dict(fk_m=e, jacobian=j)
