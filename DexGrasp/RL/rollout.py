"""Latch one squeeze action per candidate and apply it on the remaining ticks."""
import torch
from DexGrasp.simulation.grip_commands import TICKS, progress_at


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
