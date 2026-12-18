"""Online 50 Hz grasp controller for a free Sharpa wrist and 22 position drives.

The caller owns the simulation. step() measures the endpoint on scratch data
and returns one corrected command. Use a fresh controller per independent path.
"""
import ctypes as ct
import threading
import weakref
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from ._native import State, prepare
from .parameters import SCALE, DT, parameters

_CAP = 64
_N = 28


@dataclass
class Contacts:
    bodies: np.ndarray
    pos: np.ndarray
    axes: np.ndarray  # rows are the world normal (hand -> object) and two tangents
    loads: np.ndarray
    com: np.ndarray


def grasp_matrix(obs, length):
    """Map contact-frame forces to [net force, moment about COM / length]."""
    arms = (obs.pos - obs.com) / length
    axes = obs.axes
    # Cross-product matrices, one per moment arm.
    skew = np.zeros_like(axes)
    skew[:, 0, 1], skew[:, 1, 2], skew[:, 2, 0] = arms[:, 2], arms[:, 0], arms[:, 1]
    moment = axes @ (skew - skew.transpose(0, 2, 1))
    return np.concatenate((axes, moment), axis=2).reshape(-1, 6).T



_pool = threading.local()


def _release(model, scratch, fk):
    # One idle slot per thread. Live controllers never share scratch state,
    # even when several worlds use the same model and interleave feedback.
    _pool.idle = (model, scratch, fk)


def _acquire(model, owner):
    idle = getattr(_pool, "idle", None)
    _pool.idle = None
    if idle is not None and idle[0] is model:
        _, scratch, fk = idle
        mj.mj_resetData(model, scratch)
        mj.mj_resetData(model, fk)
    else:
        scratch, fk = mj.MjData(model), mj.MjData(model)
    weakref.finalize(owner, _release, model, scratch, fk).atexit = False
    return scratch, fk


class Controller:
    """Control one grasp. Geometry tags are 0 environment, 2 target, 3 hand.

    mass is the compiled target subtree mass in kg. The 29-dimensional input
    and output are wrist xyz, wxyz quaternion, and ordered joint references.
    Optional entry() ticks precede step(). Lift and loading hold the feedback
    endpoint, and do not call this controller.
    """

    def __init__(self, model, data, pregrasp, categories, mass, *, ticks=25, body=None):
        self.params = params = parameters(model)
        self.model, self.data = model, data
        if getattr(data, "model", model)._address != model._address:
            raise ValueError("Mismatched model and simulation data")
        self.categories = np.ascontiguousarray(categories, dtype=np.int32)
        if self.categories.shape != (model.ngeom,) or not {2, 3}.issubset(self.categories):
            raise ValueError("Missing hand or target geometry tags")
        if body is None:
            roots = np.unique(model.body_rootid[model.geom_bodyid[self.categories == 2]])
            if len(roots) != 1:
                raise ValueError("Specify the root body of a compound target")
            body = int(roots[0])
        if not 0 < body < model.nbody or not np.isfinite(mass) or mass <= 0 or ticks <= 0:
            raise ValueError("Invalid target, mass or tick count")
        self.weight = float(mass) * 9.8
        self.lib = prepare()
        self._scratch, self._fk = _acquire(model, self)
        self._com = self._scratch.subtree_com[body]
        self._obstacles = np.any((self.categories == 0) & (
            (model.geom_contype != 0) | (model.geom_conaffinity != 0)))
        self._lag, self._world_lag = np.empty((2, 3))
        self._state = State()
        self._q = np.ctypeslib.as_array(self._state.q)
        self._last = np.ctypeslib.as_array(self._state.last)
        self._q[:] = self._validate(pregrasp)
        self._q[7:] = np.clip(self._q[7:], *params.limits)
        self._snapshot = np.empty(mj.mj_stateSize(model, mj.mjtState.mjSTATE_INTEGRATION))
        self._max_step = np.r_[np.full(3, .015), np.full(3, .16), DT * params.velocity]
        self._tau = np.empty(model.nv)
        self._lo, self._hi, self._desired = np.empty((3, _N))
        self._measurement = (
            model._address, data._address, self._scratch._address, self._snapshot.ctypes.data,
            self.categories.ctypes.data, params.group.ctypes.data, params.finger.ctypes.data,
            params.limits.ctypes.data, self._max_step.ctypes.data, SCALE.ctypes.data,
            self._tau.ctypes.data, ct.byref(self._state),
            self._lo.ctypes.data, self._hi.ctypes.data, self._desired.ctypes.data,
        )
        self._allocate(_CAP)
        self._T = np.empty(2 * _CAP * _N)
        self._B = np.empty(_CAP * _N)
        self._index = np.empty(_N, np.int32)
        self._solution = np.empty(_N + 6 + 2 * _CAP)
        self._diagnostic = np.empty(4)
        self._wrist = np.empty(9)
        self.ticks = ticks
        self.tick = self.contact_ticks = self.exact_routes = self.rejections = 0
        self.squeeze = False

    @staticmethod
    def _validate(q):
        x = np.ascontiguousarray(q, dtype=np.float64)
        if x.shape != (29,) or not np.isfinite(x).all():
            raise ValueError("Expected a finite 29-vector")
        return x

    def _allocate(self, size):
        self._buffers = (np.empty(size, np.int32), np.empty((size, 3)),
                         np.empty((size, 3, 3)), np.empty(size))
        self._contact_args = (size, *(x.ctypes.data for x in self._buffers))
        self._jac = np.empty((size, 3, self.model.nv))

    def _jacobians(self, obs):
        """Reexpress measured link contacts at the previous commanded configuration."""
        m, d, fk = self.model, self._scratch, self._fk
        fk.qpos[:29] = self._q
        mj.mj_kinematics(m, fk)
        mj.mj_comPos(m, fk)
        ids = obs.bodies
        offsets = obs.pos - d.xpos[ids]
        rot = fk.xmat[ids].reshape(-1, 3, 3) @ d.xmat[ids].reshape(-1, 3, 3).transpose(0, 2, 1)
        points = np.ascontiguousarray(fk.xpos[ids] + (rot @ offsets[..., None])[..., 0])
        jac = self._jac[:len(ids)]
        if self.lib.point_jac(m._address, fk._address, len(ids), m.nv, ids.ctypes.data,
                              points.ctypes.data, jac.ctypes.data):
            raise ValueError("Invalid contact body")
        mj.mju_quat2Mat(self._wrist, self._q[3:7])
        jac[:, :, 3:6] = jac[:, :, 3:6] @ self._wrist.reshape(3, 3).T
        return np.ascontiguousarray(obs.axes @ jac[:, :, :_N])

    def _solve(self, obs, jac, tracking):
        points = len(obs.loads)
        positive = obs.loads > 0.
        f = obs.loads[positive]
        n = len(f)
        lo, hi = self._lo, self._hi
        grasp = grasp_matrix(obs, .05).reshape(6, -1, 3)
        d = 0
        if points <= _CAP and n > 0:
            d = self.lib.prepare(
                points, self.squeeze, self.params.palm, obs.bodies.ctypes.data,
                obs.loads.ctypes.data, jac.ctypes.data, SCALE.ctypes.data,
                self._T.ctypes.data, self._B.ctypes.data, self._index.ctypes.data,
                lo.ctypes.data, hi.ctypes.data,
            )
        if d == 0:
            # Only route before optimization. Never retry a failed numerical solve.
            from . import _conic
            self.exact_routes += 1
            return _conic.solve(obs, jac, self.params.palm, grasp, self.squeeze,
                                tracking, lo, hi, self.weight)
        if not 0 < d <= _N:
            raise RuntimeError("Invalid response dimension")
        G = grasp[:, positive]
        normal = G[:, :, 0]
        shear = np.ascontiguousarray(G[:, :, 1:].reshape(6, -1))
        B = self._B[:d*n].reshape(d, n).T
        Bsum = B.sum(axis=0)
        normalB = np.ascontiguousarray(normal @ B)
        rhs = np.ascontiguousarray(normal @ f)
        rhs[2] -= self.weight
        if self.squeeze:
            # The IP solver does not read H during pressure optimization.
            H = tracking
        else:
            T = self._T[:2*points*d].reshape(d, 2*points)
            H = T @ T.T
        weights = np.array([.25 if self.squeeze else 1.125,
                            1. if self.squeeze else .05/max(1., self.weight)**2,
                            .001, 1.e3, .6, .2-f.sum()])
        iters = self.lib.solve(
            n, d, self.squeeze, weights.ctypes.data, self._B.ctypes.data, Bsum.ctypes.data,
            H.ctypes.data, normalB.ctypes.data, shear.ctypes.data, rhs.ctypes.data,
            lo.ctypes.data, hi.ctypes.data, tracking.ctypes.data, self._index.ctypes.data,
            f.ctypes.data, 1.e-7, self._solution.ctypes.data, self._diagnostic.ctypes.data,
        )
        if iters < 0:
            return None
        return self._solution[:d+6+2*n], self._index[:d], B, normal, shear, f

    def _contact(self, obs):
        tracking = np.zeros(_N) if self.squeeze else self._desired + .1*self._last
        sol = self._solve(obs, self._jacobians(obs), tracking)
        if sol is None:
            return None
        x, active, B, normal, shear, f = sol
        if not np.isfinite(x).all():
            return None
        d = len(active)
        u = np.clip(tracking / 1.125, self._lo, self._hi)
        u[active] = np.clip(x[:d], self._lo[active], self._hi[active])
        predicted = f + B @ u[active]
        a = d + 6
        if not np.all(.6*predicted - np.hypot(x[a::2], x[a+1::2]) >= -1.e-4):
            return None
        residual = normal @ predicted + shear @ x[a:]
        residual[2] -= self.weight
        if len(f) >= 2 and np.linalg.norm(residual) / self.weight < .2:
            self.squeeze = True
        return u

    def _update(self, nominal, entry):
        ref = self._validate(nominal)
        angle = 0.
        if self._obstacles and not self.squeeze:
            # Match the calibrated NumPy dot reduction. A one-ULP difference
            # in the obstruction gate can change subsequent collision ordering.
            wrist = self.data.qpos[3:7]
            mj.mju_subQuat(self._lag, self._q[3:7], wrist)
            mj.mju_rotVecQuat(self._world_lag, self._lag, wrist)
            angle = np.linalg.norm(self._world_lag)
        while True:
            n = self.lib.feedback(*self._measurement, *self._contact_args,
                                  ref.ctypes.data, entry, self.squeeze, angle)
            if n != -2:
                break
            # Capacity exhaustion is detected before updating any policy state.
            self._allocate(max(self._scratch.ncon, 2*self._contact_args[0]))
        if n < 0:
            raise RuntimeError(f"Invalid contact readout or MuJoCo warning ({n})")
        if n:
            self.contact_ticks += 1
            u = self._contact(Contacts(*(x[:n] for x in self._buffers), self._com))
            if u is None:
                self.rejections += 1
                u = np.zeros(_N)
            self.lib.advance_control(ct.byref(self._state), u.ctypes.data, SCALE.ctypes.data)
        if not np.isfinite(self._q).all():
            raise RuntimeError("Nonfinite feedback command")
        return self._q.copy()

    def entry(self, nominal):
        if self.tick:
            raise ValueError("Vertical entry must precede grasp")
        return self._update(nominal, True)

    def step(self, nominal):
        if self.tick >= self.ticks:
            raise ValueError("Reset the controller before another grasp")
        self.tick += 1
        return self._update(nominal, False)
