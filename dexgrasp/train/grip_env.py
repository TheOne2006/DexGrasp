"""Batched Sharpa grip control on a single GPU, one shared scene per batch."""
from pathlib import Path

import mujoco
import mujoco_warp as mjw
from mujoco_warp._src.types import ContactType
import numpy as np
import torch
import torch.nn.functional as F
import warp as wp


FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TICKS = 10  # policy ticks per segment; each tick advances ten 4 ms physics steps


def geom_groups(model):
    object_body = model.body("object").id
    groups = []
    for body in model.geom_bodyid:
        if body == object_body:
            groups.append(-1)
        else:
            name = model.body(body).name
            groups.append(next((i for i, f in enumerate(FINGERS, 1) if f"_{f}_" in name), 0))
    return groups


def condition(poses, phase, tick):
    """Three ordered endpoints, segment id, and next normalized control time."""
    clock = poses.new_tensor([phase, tick / TICKS]).expand(len(poses), 2)
    return torch.cat((poses.flatten(1), clock), dim=1)


def progress_at(t, action):
    """Zero is linear; a bounded perturbation vanishes at both endpoints."""
    return t + t * (1 - t) * action.clamp(-1, 1)


def slerp(a, b, u):
    dot = (a * b).sum(-1, keepdim=True)
    b = torch.where(dot < 0, -b, b)
    theta = dot.abs().clamp(max=1).acos()
    den = theta.sin().clamp_min(1e-7)
    spherical = (((1-u)*theta).sin()*a + (u*theta).sin()*b) / den
    return F.normalize(torch.where(theta < 1e-3, torch.lerp(a, b, u), spherical), dim=-1)


class GripEnv:
    """Synchronous vector env. Each policy action is shared across six force replicas."""

    def __init__(self, scene_xml: Path, joint_order, batch_size, device, nconmax=192, njmax=768,
                 *, stable_order=False):
        if min(batch_size, nconmax, njmax) < 1:
            raise ValueError("batch size and physics buffer capacities must be positive")
        self.device = torch.device(device)
        self.batch = batch_size
        self.worlds = batch_size * 6
        m = mujoco.MjModel.from_xml_path(str(scene_xml))
        if (m.nq, m.nv, m.nu, m.nmocap) != (36, 34, 22, 1) or not np.isclose(m.opt.timestep, .004):
            raise ValueError("Expected the 4 ms Sharpa free-wrist benchmark scene")
        if (m.joint("hand_freejoint").qposadr.item(), m.joint("obj_freejoint").qposadr.item()) != (0, 29):
            raise ValueError("Unexpected hand/object freejoint layout")
        names = [m.joint(i).name.removeprefix("child-") for i in range(1, 23)]
        if len(set(joint_order)) != 22 or set(names) != set(joint_order):
            raise ValueError("Hand specification and scene joint names differ")
        self.q_order = torch.tensor([joint_order.index(n) for n in names], device=device)
        self.finger = torch.tensor([1 + FINGERS.index(n.split("_")[1]) for n in joint_order], device=device)
        actuator_joints = m.actuator_trnid[:, 0]
        if (set(actuator_joints) != set(range(1, 23))
                or np.any(m.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
                or not np.all(m.actuator_gear[:, 0] == 1)):
            raise ValueError("Expected one unit-gear joint actuator per Sharpa joint")
        self.ctrl_order = self.q_order[torch.as_tensor(actuator_joints - 1, device=device).long()]
        self.object_body = m.body("object").id
        self.geom_groups = torch.tensor(geom_groups(m), device=device)
        # Benchmark applies 10 m/s² times the nominal 0.1 kg object mass.
        self.force = torch.eye(3, device=device).repeat_interleave(2, 0)
        self.force[::2].neg_()
        with wp.ScopedDevice(str(self.device)):
            self.model = mjw.put_model(m)
            if stable_order:
                from mujoco_warp._src.types import DeterminismType
                self.model.opt.deterministic = int(DeterminismType.CONTACTS | DeterminismType.CONSTRAINT)
            self.data = mjw.make_data(m, nworld=self.worlds, nconmax=nconmax, njmax=njmax)
            # Capture on Warp's non-default CUDA stream. Replay uses PyTorch's current stream.
            with wp.ScopedCapture() as capture:
                mjw.step(self.model, self.data)
            self.graph = capture.graph
            wp.synchronize_device()
        self.qpos = wp.to_torch(self.data.qpos)
        self.qvel = wp.to_torch(self.data.qvel)
        self.ctrl = wp.to_torch(self.data.ctrl)
        self.wrist = wp.to_torch(self.data.mocap_pos)[:, 0]
        self.rotation = wp.to_torch(self.data.mocap_quat)[:, 0]
        self.wrench = wp.to_torch(self.data.xfrc_applied)[:, self.object_body]
        self.act_force = wp.to_torch(self.data.actuator_force)
        self.next_tick = 2*TICKS

    def _stream(self):
        return wp.ScopedStream(wp.stream_from_torch(self.device), sync_enter=False)

    def contact_features(self):
        """Active hand-object contact counts and deepest penetration for palm and five fingers."""
        c = self.data.contact
        geom = wp.to_torch(c.geom).long().clamp(0, len(self.geom_groups)-1)
        g1, g2 = self.geom_groups[geom].unbind(dim=1)
        dist = wp.to_torch(c.dist)
        exported = int(ContactType.CONSTRAINT | ContactType.PASSIVE)
        active = ((torch.arange(len(dist), device=self.device) < wp.to_torch(self.data.nacon))
                  & ((wp.to_torch(c.type) & exported) != 0) & (dist <= .001)
                  & (((g1 == -1) & (g2 >= 0)) | ((g2 == -1) & (g1 >= 0))))
        world = wp.to_torch(c.worldid).long().clamp(0, self.worlds-1)
        bins = world*6 + torch.maximum(g1, g2).clamp(0, 5)
        count = dist.new_zeros(self.worlds*6)
        depth = torch.zeros_like(count)
        count.scatter_add_(0, bins, active.float())
        depth.scatter_reduce_(0, bins, torch.where(active, -1000*dist, 0), reduce="amax")
        return torch.cat((count.view(-1, 6).log1p(), depth.view(-1, 6)), dim=1)[::6]

    def _command(self, xyz, quat, joints):
        self.wrist.copy_(xyz.repeat_interleave(6, dim=0))
        self.rotation.copy_(quat.repeat_interleave(6, dim=0))
        self.ctrl.copy_(joints[:, self.ctrl_order].repeat_interleave(6, dim=0))

    @torch.no_grad()
    def reset(self, poses, object_pose):
        self.poses = torch.as_tensor(poses, device=self.device, dtype=torch.float32).clone()
        if self.poses.shape != (self.batch, 3, 29):
            raise ValueError("Expected batch × three stages × 29 world-space pose values")
        pre = self.poses[:, 0]
        obj = torch.as_tensor(object_pose, device=self.device, dtype=torch.float32).expand(self.batch, 7).clone()
        for q in (self.poses, obj):
            if not q.isfinite().all() or not torch.allclose(q[..., 3:7].norm(dim=-1),
                                                           torch.ones_like(q[..., 0]), atol=1e-3):
                raise ValueError("Expected finite poses with unit wxyz quaternions")
            q[..., 3:7] = F.normalize(q[..., 3:7], dim=-1)
        self.origin = obj.repeat_interleave(6, dim=0)
        with self._stream():
            mjw.reset_data(self.model, self.data)
            self.qpos[:, :7] = pre[:, :7].repeat_interleave(6, dim=0)
            self.qpos[:, 7:29] = pre[:, 7:][:, self.q_order].repeat_interleave(6, dim=0)
            self.qpos[:, 29:] = self.origin
            self._command(pre[:, :3], pre[:, 3:7], pre[:, 7:])
            mjw.forward(self.model, self.data)
        # Only hand and object can collide in this floating scene. Count initial
        # hand-hand and hand-object penetrations, ignoring inactive contact slots.
        contacts = self.data.contact
        dist = wp.to_torch(contacts.dist)
        world = wp.to_torch(contacts.worldid).long()
        count = wp.to_torch(self.data.nacon)
        exported = int(ContactType.CONSTRAINT | ContactType.PASSIVE)
        active = ((torch.arange(dist.numel(), device=self.device) < count)
                  & ((wp.to_torch(contacts.type) & exported) != 0))
        depth = torch.zeros(self.worlds, device=self.device)
        depth.scatter_reduce_(0, world.clamp(0, self.worlds-1), torch.where(active, -dist, 0), reduce="amax")
        if (count > dist.numel()).any():
            raise RuntimeError("Initial contact buffer overflow; increase nconmax")
        self.valid = depth <= .01
        self.next_tick = 0
        self.progress = pre.new_zeros(self.batch, 6)
        return self.observe()

    def observe(self):
        phase, slot = divmod(min(self.next_tick, 2*TICKS-1), TICKS)
        ref = condition(self.poses, phase, slot + 1)
        # One pre-force replica supplies feedback. All replicas receive the very same command.
        feedback = torch.cat((self.qpos[::6], self.qvel[::6], self.act_force[::6], self.progress), dim=-1)
        return torch.cat((ref, feedback.nan_to_num().clamp(-1e4, 1e4)), dim=-1)

    def _advance(self, steps):
        for _ in range(steps):
            wp.capture_launch(self.graph)
        self.valid &= self.qpos.isfinite().all(1) & self.qvel.isfinite().all(1)

    @torch.no_grad()
    def step(self, action, *, squeeze_gain=None):
        if self.next_tick >= 2*TICKS:
            raise RuntimeError("reset before starting another episode")
        if action.shape != (self.batch, 6) or action.device != self.device:
            raise ValueError("Expected six actions per candidate on the environment device")
        phase, slot = divmod(self.next_tick, TICKS)
        a, b = self.poses[:, phase], self.poses[:, phase + 1]
        target_joints = b[:, 7:]
        if squeeze_gain is not None:
            if phase != 1 or squeeze_gain.shape != (self.batch, 5) or squeeze_gain.device != self.device:
                raise ValueError("Five finger gains on the environment device are valid only during squeeze")
            # Retain the generated closing direction. Bound the additional target by
            # half the original motion and 0.12 rad per joint. Zero reproduces the anchor.
            excursion = (target_joints - a[:, 7:]).clamp(-.24, .24)
            target_joints = target_joints + excursion * squeeze_gain.clamp(-.5, .5)[:, self.finger-1]
        self.progress = torch.maximum(self.progress, progress_at((slot + 1) / TICKS, action))
        wrist_t = self.progress[:, :1]
        with self._stream():
            self._command(torch.lerp(a[:, :3], b[:, :3], wrist_t),
                          slerp(a[:, 3:7], b[:, 3:7], wrist_t),
                          torch.lerp(a[:, 7:], target_joints, self.progress[:, self.finger]))
            self._advance(10)
            self.next_tick += 1
            if self.next_tick == TICKS:
                self.progress.zero_()
            done = self.next_tick == 2*TICKS
            reward = action.new_zeros(self.batch)
            info = {}
            if done:
                self.wrench[:, :3] = self.force.repeat(self.batch, 1)
                passed = self.valid.clone()
                cos_half = np.cos(np.deg2rad(15)/2)
                for _ in range(10):
                    self._advance(50)
                    delta = (self.qpos[:, 29:32] - self.origin[:, :3]).norm(dim=1)
                    cos_angle = (self.qpos[:, 32:] * self.origin[:, 3:]).sum(1).abs()
                    passed &= self.valid & (delta < .05) & (cos_angle > cos_half)
                if wp.to_torch(self.data.overflow).any():
                    raise RuntimeError("MJWarp physics buffer overflow; inspect warnings and increase capacity")
                dirs = passed.view(self.batch, 6)
                success = dirs.all(1)
                reward = .5 * dirs.float().mean(1) + .5 * success.float()
                info = {"direction_pass": dirs, "six_pass": success}
        return self.observe(), reward, done, info
