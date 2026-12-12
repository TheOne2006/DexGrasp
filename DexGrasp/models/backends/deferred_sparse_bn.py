"""Local sparse BN for training, with count-weighted global running buffers."""
import torch
from torch import distributed as dist


def normalize(bn, x):
    scale = getattr(bn, 'preactivation_scale', 1.)
    y, mean, inv = torch.ops.aten.native_batch_norm.default(
        x, bn.weight, bn.bias, None, None, True, 0., bn.eps / (scale * scale))
    mean, inv = mean.detach(), inv.detach()
    if scale != 1.:
        # BN(x/s, eps/s²) = BN(x, eps); running statistics remain in x units.
        mean, inv = mean.float() * scale, inv.float() / scale
    bn.hpc_local_stats = (mean, inv, x.shape[0])
    return y


class RunningStatsPlan:
    def __init__(self, modules):
        device = modules[0].running_mean.device
        self.sizes = [bn.num_features for bn in modules]
        indices = torch.arange(len(modules)).repeat_interleave(torch.tensor(self.sizes))
        self.channel_to_module = indices.to(device)
        eps = torch.tensor([bn.eps for bn in modules], dtype=torch.float64)
        self.eps = eps[indices].to(device)
        self.by_momentum = _buffer_groups(modules)
        self.mean_buffers = [bn.running_mean for bn in modules]
        self.var_buffers = [bn.running_var for bn in modules]
        self.counters = [bn.num_batches_tracked for bn in modules]


def _buffer_groups(modules):
    return [(momentum, [i for i, bn in enumerate(modules) if bn.momentum == momentum])
            for momentum in sorted({bn.momentum for bn in modules})]


@torch.no_grad()
def begin(modules, plan=None):
    means, invs, counts = [], [], []
    for bn in modules:
        mean, inv, n = bn.hpc_local_stats
        del bn.hpc_local_stats
        means.append(mean)
        invs.append(inv)
        counts.append(n)
    mean = torch.cat(means).double()
    inv = torch.cat(invs).double()
    if plan is None:
        n = mean.new_tensor([count for bn, count in zip(modules, counts) for _ in range(bn.num_features)])
        eps = mean.new_tensor([bn.eps for bn in modules for _ in range(bn.num_features)])
    else:
        # A fresh pinned buffer per submission lets the allocator protect each in-flight copy.
        host_counts = torch.tensor(counts, dtype=torch.int32, device='cpu', pin_memory=mean.is_cuda)
        sizes = host_counts.to(mean.device, non_blocking=True)
        n = sizes.index_select(0, plan.channel_to_module).double()
        eps = plan.eps
    var = (inv.reciprocal().square() - eps).clamp_min_(0)
    packet = torch.stack((mean*n, (var+mean.square())*n, n))
    return packet, dist.all_reduce(packet, async_op=True)


@torch.no_grad()
def finish(modules, flight, plan=None):
    packet, work = flight
    work.wait()
    first, second, n = packet.unbind()
    mean = first/n
    unbiased_var = ((second/n-mean.square()).clamp_min_(0)*n)/(n-1)
    sizes = plan.sizes if plan is not None else [bn.num_features for bn in modules]
    groups = plan.by_momentum if plan is not None else _buffer_groups(modules)
    means = mean.float().split(sizes)
    variances = unbiased_var.float().split(sizes)
    mean_buffers = plan.mean_buffers if plan is not None else [bn.running_mean for bn in modules]
    var_buffers = plan.var_buffers if plan is not None else [bn.running_var for bn in modules]
    counters = plan.counters if plan is not None else [bn.num_batches_tracked for bn in modules]
    for momentum, indices in groups:
        torch._foreach_lerp_([mean_buffers[i] for i in indices], [means[i] for i in indices], momentum)
        torch._foreach_lerp_([var_buffers[i] for i in indices], [variances[i] for i in indices], momentum)
    torch._foreach_add_(counters, 1)
