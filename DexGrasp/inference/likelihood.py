"""Euler integration of a conditional flow and its Hutchinson log-density estimate."""
import torch


def integrate(field, initial, probe, steps):
    """Gaussian log prior (up to a constant) and signed CNF log-density change."""
    x = initial.float()
    prior = -0.5 * x.flatten(1).square().sum(1)
    change = torch.zeros_like(prior)
    for step in range(steps):
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            t = x.new_full((len(x),), step / steps)
            velocity = field(x, t).float()
            vjp, = torch.autograd.grad((velocity * probe).sum(), x)
        with torch.no_grad():
            change -= (probe * vjp).flatten(1).sum(1) / steps
            x = x + velocity / steps
    return x.detach(), prior, change
