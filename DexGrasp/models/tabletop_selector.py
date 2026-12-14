"""Tabletop pre-projection evaluator. All indexing here is local to one stable pose."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from DexGrasp.artifacts import sha256
from DexGrasp.data.formal_corpus import batched_fk
from DexGrasp.models.tabletop_evaluator import TabletopEvaluator

T2_SHA256 = "c11562787e6171b7aada0ecdd7447bd2a6308acf7a5d3d76ceca34ec9f8208e6"
EVALUATOR_SHA256 = "e76a73886a407af18ddcaba2cb0808d843dca5ac10e7e9a89f974207779a642e"


def select_five(logit, valid):
    """Stable ascending candidate order on ties. Never use -1 for array lookup."""
    x, mask = np.asarray(logit), np.asarray(valid)
    if (x.ndim != 1 or x.size % 5 or x.shape != mask.shape or mask.dtype.kind != "b"
            or x.dtype.kind != "f" or not np.isfinite(x[mask]).all()):
        raise ValueError("Expected five ordered candidates per direction and finite valid logits")
    by_group = np.where(mask, x, -np.inf).reshape(-1, 5)
    best = np.argmax(by_group, axis=1) + np.arange(0, len(x), 5)
    return np.where(mask.reshape(-1, 5).any(axis=1), best, -1)


def grasp_geometry(direct_controls, pose, order, hand, ik_valid):
    """Stage 1 FK in scaled object metres, and actual native wrist +Z in object axes."""
    q = np.asarray(direct_controls, dtype=np.float64)
    pose = np.asarray(pose, dtype=np.float64)
    passed = np.asarray(ik_valid)
    order = np.asarray(order)
    if (q.ndim not in (2, 3) or q.shape[1:] not in ((3, 29), (29,)) or passed.shape != (len(q),)
            or passed.dtype.kind != "b" or order.dtype.kind not in "iu"
            or not np.array_equal(np.sort(order), np.arange(22))):
        raise ValueError("Expected direct [N,3,29], bool IK mask and native-to-spec permutation")
    if (pose.shape != (7,) or not np.isfinite(pose).all()
            or abs(np.linalg.norm(pose[3:])-1) >= 1e-4):
        raise ValueError("Expected world-from-object xyz + unit wxyz")
    # v1 checks all three frames. v2 supplies the actual grasp frame only.
    frames = q[:, None] if q.ndim == 2 else q
    valid = passed & np.isfinite(frames).all(axis=(1, 2))
    valid &= (np.abs(np.linalg.norm(frames[..., 3:7], axis=-1)-1) < 1e-4).all(axis=1)
    fk = np.full((len(q), 21, 3), np.nan, np.float32)
    wrist = np.full((len(q), 3), np.nan, np.float32)
    if valid.any():
        u = q[valid] if q.ndim == 2 else q[valid, 1]
        obj = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
        rot = Rotation.from_quat(u[:, 3:7], scalar_first=True).as_matrix()
        frame = obj.T @ rot @ np.asarray(hand.spec["official_from_grasp_rotation"])
        local = batched_fk(hand, u[:, 7:][:, np.argsort(order)])
        fk[valid] = local @ frame.swapaxes(-1, -2) + ((u[:, :3]-pose[:3]) @ obj)[:, None]
        wrist[valid] = rot[:, :, 2] @ obj
        if not np.isfinite(fk[valid]).all():
            raise FloatingPointError("Nonfinite Tabletop FK")
    return fk, wrist, valid


class TabletopSelector:
    def __init__(self, t2_path, evaluator_path, device):
        if sha256(Path(t2_path)) != T2_SHA256 or sha256(Path(evaluator_path)) != EVALUATOR_SHA256:
            raise ValueError("Unapproved Tabletop evaluator or T2 parent")
        self.device = torch.device(device)
        model = TabletopEvaluator.from_checkpoint(t2_path)
        state = torch.load(evaluator_path, map_location="cpu", weights_only=False)
        if state["identity"]["parent"] != T2_SHA256 or state["step"] != 4467:
            raise ValueError("Wrong evaluator parent or training step")
        model.load_state_dict(state["model"], strict=True)
        self.model = model.eval().requires_grad_(False).to(self.device)
        if self.device.type == "cuda":
            encoder = self.model.backbone.object_encoder
            encoder.fps_backend = "triton"
            encoder.select_tokens_before_slice = True

    @torch.no_grad()
    def score(self, cloud, direct_controls, pose, order, hand, ik_valid, batch_size=256):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Invalid scoring batch size")
        fk, wrist, valid = grasp_geometry(direct_controls, pose, order, hand, ik_valid)
        obj, scene, mask = (np.asarray(cloud[k]) for k in ("object_points", "scene_points", "scene_mask"))
        if (obj.shape != (1024, 3) or scene.shape != (2048, 3) or mask.shape != (2048,)
                or not np.isfinite(obj).all() or not np.isfinite(scene).all()
                or not np.isin(mask, [0, 1]).all() or mask.sum() != 512):
            raise ValueError("Invalid object/scene pair or foreground mask")
        center = obj.mean(axis=0, dtype=np.float64).astype(np.float32)
        values = np.full((len(fk), 2), np.nan, np.float32)
        indices = np.flatnonzero(valid)
        if indices.size:
            def tensor(array):
                return torch.as_tensor(np.ascontiguousarray(array), device=self.device)
            def points(array):
                return tensor((array.astype(np.float32)-center)/.2)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                t, c = self.model.encode(points(obj)[None], points(scene)[None], tensor(mask.astype(bool))[None])
                if self.device.type == "cuda":
                    t = t.bfloat16()
                for start in range(0, len(indices), batch_size):
                    ids = indices[start:start+batch_size]
                    ctx = self.model.condition(t.expand(len(ids), -1, -1), c.expand(len(ids), -1, -1),
                                               tensor(wrist[ids]))
                    values[ids] = torch.stack(self.model(ctx, points(fk[ids])), dim=1).cpu().numpy()
            if not np.isfinite(values[valid]).all():
                raise FloatingPointError("Nonfinite Tabletop evaluator output")
        return dict(fk=fk, wrist=wrist, valid=valid, logit=values[:, 0].copy(), score=values[:, 1].copy())
