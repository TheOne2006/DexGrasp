"""Count-weighted SyncBN for nonempty per-rank sparse batches."""
import torch
from torch import distributed as dist
from torch.nn.modules._functions import SyncBatchNorm as TorchSyncFunction


class _NonemptySyncNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, weight, bias, running_mean, running_var, eps, momentum, group, world):
        channels = features.shape[1]
        mean, invstd = torch.batch_norm_stats(features, eps)
        count = mean.new_full((1,), features.shape[0])
        stats = torch.cat((mean, invstd, count))
        gathered = stats.new_empty(world*stats.numel())
        dist.all_gather_into_tensor(gathered, stats, group=group)
        means, invstds, counts = gathered.view(world,-1).split((channels,channels,1),dim=1)
        # Every input cloud has at least one voxel at each strided resolution.
        # No data-dependent filtering of ranks or CUDA-to-host synchronization.
        mu, inv = torch.batch_norm_gather_stats_with_counts(features, means, invstds,
            running_mean, running_var, momentum, eps, counts.reshape(-1))
        ctx.process_group = group
        ctx.save_for_backward(features, weight, mu, inv, counts.int())
        return torch.batch_norm_elemt(features, weight, bias, mu, inv, eps)

    backward = staticmethod(TorchSyncFunction.backward)


def apply_sparse_norm(bn, features):
    if getattr(bn, 'defer_sparse_moments', False) and bn.training:
        from .deferred_sparse_bn import normalize
        return normalize(bn, features)
    if (not getattr(bn,'nonempty_sparse',False) or not bn.training or not features.is_cuda
            or not dist.is_initialized() or bn.momentum is None):
        return bn(features)
    group = bn.process_group or dist.group.WORLD
    world = dist.get_world_size(group)
    if world == 1:
        return bn(features)
    if features.shape[0] == 0:
        raise ValueError('indexed sparse batches require a voxel on every rank')
    if bn.track_running_stats:
        bn.num_batches_tracked.add_(1)
    return _NonemptySyncNorm.apply(features.contiguous(), bn.weight, bn.bias,
        bn.running_mean, bn.running_var, bn.eps, bn.momentum, group, world)
