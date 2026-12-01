"""Approach trajectory imitation policy."""
from torch import nn
from DexGrasp.RL.agents.networks import network, CONDITION_DIM


class ApproachBC(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = network(CONDITION_DIM, 6)

    def forward(self, ref):
        # Only the approach segment has intermediate demonstration targets.
        return self.net(ref).tanh() * (1 - ref[:, -2:-1])
