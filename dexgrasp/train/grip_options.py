"""Contextual residual choices before or during squeeze, with a frozen BC approach."""
import torch
from torch import nn

from .grip_policy import ApproachBC, CONDITION_DIM
from .grip_env import FINGERS, TICKS, progress_at


OPTION_NAMES = ("anchor", "early", "late", "stronger", "weaker",
                "thumb_stronger", "thumb_weaker", "thumb_first")


class GripOptions(nn.Module):
    """Estimate paired physical reward changes for eight bounded squeeze commands."""

    def __init__(self, joint_order, *, use_contact=False, delayed=False):
        super().__init__()
        self.delayed = delayed
        self.use_contact = use_contact or delayed
        self.approach = ApproachBC().requires_grad_(False)
        groups = torch.tensor([[name.split("_")[1] == f for f in FINGERS] for name in joint_order]).float()
        self.register_buffer("groups", groups / groups.sum(dim=0))
        # One timing channel for the wrist and five for the fingers; wrist stays nominal.
        timing = torch.zeros(len(OPTION_NAMES), 6)
        timing[1, 1:], timing[2, 1:] = 0.8, -0.8
        timing[7, 1], timing[7, 2:] = 0.8, -0.4
        gain = torch.zeros(len(OPTION_NAMES), 5)
        gain[3], gain[4] = 0.5, -0.5
        gain[5, 0], gain[5, 1:] = 0.5, -0.25
        gain[6, 0], gain[6, 1:] = -0.25, 0.5
        self.register_buffer("timing", timing)
        self.register_buffer("gain", gain)
        n_features = 5*5 + 4 + 12*int(self.use_contact) + int(delayed)
        self.register_buffer("center", torch.zeros(n_features))
        self.register_buffer("scale", torch.ones(n_features))
        self.register_buffer("coef", torch.zeros(n_features, len(OPTION_NAMES)))
        self.register_buffer("bias", torch.zeros(len(OPTION_NAMES)))

    def features(self, env, *, phase=0.0, contact=None):
        """Measure tracking, object motion and optional contacts at the decision time."""
        grasp, squeeze = env.poses[:, 1], env.poses[:, 2]
        q = env.qpos[::6]
        v = env.qvel[::6]
        qj = q[:, 7:29][:, env.q_order.argsort()]
        effort = env.act_force[::6][:, env.ctrl_order.argsort()]
        movement = squeeze[:, 7:] - grasp[:, 7:]
        values = torch.cat((
            grasp[:, 7:] @ self.groups, movement @ self.groups,
            movement.abs() @ self.groups, (grasp[:, 7:] + phase*movement - qj).abs() @ self.groups,
            torch.log1p(effort.abs()) @ self.groups,
            (q[:, :3] - grasp[:, :3]).norm(dim=-1, keepdim=True),
            (q[:, 29:32] - env.origin[::6, :3]).norm(dim=-1, keepdim=True),
            v[:, -6:-3].norm(dim=-1, keepdim=True),
            v[:, -3:].norm(dim=-1, keepdim=True)), dim=1)
        if self.use_contact:
            values = torch.cat((values, env.contact_features() if contact is None else contact), dim=1)
        if self.delayed:
            values = torch.cat((values, torch.full_like(values[:, :1], phase)), dim=1)
        return values.nan_to_num().clamp(-1e3, 1e3)

    def choose(self, features):
        expected = ((features - self.center) / self.scale).clamp(-5, 5) @ self.coef + self.bias
        # Retain the anchor unless the estimated reward advantage exceeds 0.01.
        expected[:, 0] = .01
        return expected.argmax(dim=-1)

    @torch.no_grad()
    def fit(self, features, rewards, ridge=128.0):
        """One row per start state, all alternatives replayed. Regularize slopes only."""
        if rewards.shape != (len(features), len(OPTION_NAMES)) or len(features) < 2:
            raise ValueError("Expected a paired reward table for all squeeze options")
        self.center.copy_(features.mean(0))
        self.scale.copy_(features.std(0, unbiased=False).clamp_min(1e-4))
        x = ((features-self.center)/self.scale).clamp(-5, 5).double()
        y = (rewards-rewards[:, :1]).double()
        xc = x-x.mean(0)
        coef = torch.linalg.solve(xc.T@xc + ridge*torch.eye(x.shape[1], device=x.device, dtype=x.dtype),
                                  xc.T@(y-y.mean(0)))
        self.coef.copy_(coef)
        self.bias.copy_(y.mean(0)-x.mean(0)@coef)

    def approach_action(self, obs):
        return self.approach(obs[:, :CONDITION_DIM])


class OptionRollout:
    """Latch one squeeze decision per candidate, before the force test starts."""

    def __init__(self, model, batch):
        self.model = model
        self.start = model.center.new_full((batch,), -1, dtype=torch.long)
        self.option = torch.zeros_like(self.start)
        self.context = model.center.new_zeros((batch, len(model.center)))

    def command(self, env, obs, tick, *, forced=None, siblings=1):
        if tick < TICKS:
            return self.model.approach_action(obs), None
        k = tick - TICKS  # nominal squeeze ticks already executed
        phase = k / TICKS
        if self.model.delayed and 1 <= k <= 7:
            contact = env.contact_features()
            available = (contact[:, :6] > 0).any(1) | (k == 7)
            x = self.model.features(env, phase=phase, contact=contact)
        elif not self.model.delayed and k == 0:
            available = torch.ones_like(self.start, dtype=torch.bool)
            x = self.model.features(env)
        else:
            available = None
        if available is not None:
            # Paired training alternatives observe one common pre-intervention state.
            if siblings > 1:
                available = available[::siblings].repeat_interleave(siblings)
                x = x[::siblings].repeat_interleave(siblings, dim=0)
            new = (self.start < 0) & available
            choice = self.model.choose(x) if forced is None else forced
            self.option = torch.where(new, choice, self.option)
            self.context = torch.where(new[:, None], x, self.context)
            self.start = torch.where(new, k, self.start)
        timing, gain = self.model.timing[self.option], self.model.gain[self.option]
        if self.model.delayed:
            timing, gain = remaining_command(timing, gain, self.start, k)
        return timing, gain


def remaining_command(timing, gain, start, tick):
    """Apply a timing curve and an endpoint ramp only over the remaining phase."""
    t = (tick + 1) / TICKS
    onset = start.clamp_min(0)[:, None] / TICKS
    local = ((t - onset) / (1 - onset)).clamp(0, 1)
    # progress_at(t, effective) = onset + (1-onset)*progress_at(local, timing).
    effective = timing * (local / t)
    progress = progress_at(t, effective[:, 1:])
    # GripEnv interpolates the adjusted endpoint. Cancel this factor so the
    # extra joint excursion grows linearly from zero at the decision.
    return effective, gain * local / progress.clamp_min(1e-6)
