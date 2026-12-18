"""Device-only batched control for MJWarp 4.1 mixed Sharpa worlds.

All state lives on Warp's current stream. A captured call does one endpoint
force query at the *previous* command, FK at the previous bounded joint target,
and one feedback update. It never advances the physics clock. Inactive worlds
keep their last targets, which is important for mixed preamble lengths.
"""
from copy import copy
import warnings

import mujoco
import mujoco_warp as mjw
from mujoco_warp._src.smooth import kinematics1
import numpy as np
import warp as wp

from ._cuda import kernels, launch
from .parameters import parameters, DT

_FAST_CAPACITY = 64
_TARGETS = ("ctrl", "mocap_pos", "mocap_quat")


def _topology(model, target):
    # Rigid-object mixed worlds have identical body indices, but not geom IDs.
    body = model.geom_bodyid.astype(np.int32)
    kind = np.zeros(model.nbody, np.int32)
    kind[model.body_rootid == model.jnt_bodyid[0]] = 3
    kind[model.body_rootid == target] = 2
    if not {2, 3}.issubset(kind):
        raise ValueError("Expected a free hand and one free target")
    chain = np.zeros_like(kind)
    for i in range(1, model.nbody):
        chain[i] = chain[model.body_parentid[i]]
        start = model.body_jntadr[i]
        for j in range(start, start + model.body_jntnum[i]):
            if 1 <= j <= 22:
                chain[i] |= 1 << (j - 1)
    return body, kind, chain


def _shadow(data, names):
    """Private outputs for the query, share only inputs and transient scratch.

    MJWarp rebuilds contact/constraint and collision scratch on every step.
    The integration state and derived arrays used by snapshots or applied
    forces must survive an endpoint query (including inactive worlds).
    """
    tmp = copy(data)
    for key in names:
        setattr(tmp, key, wp.clone(getattr(data, key)))
    return tmp


class Controller:
    def __init__(self, packed, data):
        self.data = data
        self.m = packed.warp_model
        self.native = m = packed.carrier_model
        self.device = device = data.qpos.device
        self.n = n = data.nworld
        if not device.is_cuda or device != wp.get_device():
            raise ValueError("Select the batch CUDA device before allocating feedback")
        if (m.opt.cone != mujoco.mjtCone.mjCONE_ELLIPTIC or
                abs(m.opt.timestep*5-DT) > 1e-10 or m.na or m.nplugin or m.nflex):
            raise ValueError("Expected elliptic rigid Sharpa contact at 4 ms")
        # Each accepted contact consumes at least one constraint. Only the
        # exceptional large patches need global KKT storage, shared by eight
        # strided workers irrespective of the number of worlds.
        self.capacity = max(data.njmax, _FAST_CAPACITY + 1)
        self.func = kernels(device.context, device.arch, self.capacity)
        self.obj = int(packed.hosts[0]._obj_active_bodyid)
        p = parameters(m)
        self.palm = p.palm
        self.body, self.kind, self.chain, self.group, self.finger = [
            wp.array(arr, dtype=wp.int32) for arr in
            (*_topology(m, self.obj), p.group, p.finger)]
        self.cal = wp.array(np.r_[p.limits.ravel(), DT*p.velocity, p.kp], dtype=wp.float64)
        self.weight = wp.empty(n, dtype=wp.float64)
        self.state = wp.zeros((n, 99), dtype=wp.float64)
        self.stats = wp.zeros((n, 6), dtype=wp.int32)
        self.counts = wp.zeros(n, dtype=wp.int32)
        self.ids = wp.empty((n, self.capacity), dtype=wp.int32)
        self.overflow = wp.zeros(n, dtype=wp.int32)
        self.workers = min(8, n)
        self.large = wp.empty(self.workers*(32768 + self.capacity*1664), dtype=wp.uint8)
        self.patch = wp.empty(n*69632, dtype=wp.uint8)
        self.query = _shadow(data, (*_TARGETS, "history", "qacc_warmstart", "qacc", "act_dot",
                                    "xpos", "xquat", "xipos", "xiquat", "cdof", "subtree_com",
                                    "xaxis", "xanchor", "overflow"))
        self.fk = _shadow(data, ("qpos", "xpos", "xquat", "xaxis", "xanchor"))

    def _previous(self):
        for field in _TARGETS:
            wp.copy(getattr(self.query, field), getattr(self.data, field))

    def reset(self, packed):
        if packed.carrier_model is not self.native or len(packed.world_host_indices) != self.n:
            raise ValueError("Controller reused with different topology or capacity")
        masses = np.array([h._model.body_subtreemass[self.obj] for h in packed.hosts])
        if not np.all(np.isfinite(masses) & (masses > 0)):
            raise ValueError("Invalid target mass")
        self.weight.assign(masses[packed.world_host_indices]*9.8)
        self.state.zero_()
        self.stats.zero_()
        self.overflow.zero_()
        self.query.overflow.zero_()
        self._previous()
        wp.copy(self.fk.qpos, self.data.qpos)
        launch(self.func["initialize"], wp.get_stream(self.device), self.n,
               (self.data.qpos, self.fk.qpos, self.state, self.cal), (self.native.nq,))

    def step(self, clock, lengths):
        """Capture-safe. Only corrected hand targets are written to the live state."""
        q, fk, d, m = self.query, self.fk, self.data, self.native
        stream = wp.get_stream(self.device)
        wp.copy(q.qacc_warmstart, d.qacc_warmstart)
        if d.history.size:
            wp.copy(q.history, d.history)
        mjw.forward(self.m, q)
        kinematics1(self.m, fk)
        self.counts.zero_()
        c = q.contact
        stride = c.efc_address.shape[1]
        launch(self.func["collect"], stream, (max(q.naconmax, self.n) + 127)//128,
               (q.nacon, c.worldid, c.geom, c.efc_address, self.body, self.kind, clock, lengths,
                self.counts, self.ids, q.overflow, self.overflow), (q.naconmax, stride, self.n), threads=128)
        inputs = (clock, lengths, self.state, self.patch, self.large, self.stats, self.counts, self.ids,
                  self.kind, self.body, self.group, self.chain, self.finger, self.cal, self.weight,
                  q.qpos, c.pos, c.frame, c.geom, c.efc_address, q.efc.force, q.subtree_com,
                  q.xpos, q.xquat, q.xanchor, q.xaxis, fk.xpos, fk.xquat, fk.xanchor, fk.xaxis,
                  fk.qpos, d.ctrl, d.mocap_pos, d.mocap_quat)
        sizes = (self.palm, self.obj, stride, q.efc.force.shape[1], m.nq, m.nbody, m.njnt, self.n)
        for name, shared in (("feedback", 40960), ("wide_feedback", 65536)):
            launch(self.func[name], stream, self.n, inputs, sizes, shared=shared)
        launch(self.func["large_feedback"], stream, self.workers, inputs, sizes, shared=4096)
        self._previous()

    def check(self):
        """Read diagnostics only at a batch boundary. Never accept a partial contact set."""
        from DexGrasp.envs.dexonomy.physics.mujoco_warp_env import check_warp_allocation
        sensor = copy(self.query)
        sensor.overflow = self.overflow
        check_warp_allocation(sensor, mjw.OverflowType, context="feedback sensor")
        stats = self.stats.numpy()
        invalid = (stats[:, 2] > self.capacity) | (stats[:, 4] != 0)
        if np.any(invalid):
            ix = int(np.flatnonzero(invalid)[0])
            raise RuntimeError(f"Feedback failed in world {ix}, ticks/contact/max/latch/errors/rejected {stats[ix]}")
        rejected = int(stats[:, 5].sum())
        if rejected:
            warnings.warn(f"Sharpa MPC held the previous command on {rejected} rejected ticks",
                          RuntimeWarning, stacklevel=2)
        return dict(rejected=rejected, ticks=int(stats[:, 0].sum()), contact_ticks=int(stats[:, 1].sum()),
                    max_contacts=int(stats[:, 2].max()), latched_ticks=int(stats[:, 3].sum()))
