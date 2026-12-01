"""Direct and residual squeeze actor/critic."""
import torch
from torch import nn
from DexGrasp.RL.agents.networks import network, CONDITION_DIM, OBS_DIM


class GripPolicy(nn.Module):
    def __init__(self, baseline=None):
        super().__init__()
        self.baseline = baseline
        if baseline is not None:
            baseline.requires_grad_(False)
        self.actor = network(OBS_DIM, 6)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.critic = network(OBS_DIM, 1)
        self.log_std = nn.Parameter(torch.full((6,), -0.7))

    def forward(self, obs):
        return self.actor(obs), self.log_std.clamp(-4., 1.).exp(), self.critic(obs).squeeze(-1)

    def action(self, obs, latent):
        action = latent.tanh()
        if self.baseline is not None:
            action = (self.baseline(obs[:, :CONDITION_DIM]) + 0.25*action).clamp(-1, 1)
        return action
