"""Conditional FM and FlowMap inference on encoded point clouds."""
from contextlib import contextmanager

import torch


@contextmanager
def evaluation(model):
    previous = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(previous)


def repeat_context(context, candidates):
    if candidates == 1:
        return context

    from ..models.shared.conditioning import EncodedCondition

    def repeat(x):
        return None if x is None else x.repeat_interleave(candidates, dim=0)
    kv = None if context.kv is None else tuple(tuple(tuple(repeat(x) for x in branch)
                                                for branch in block) for block in context.kv)
    return EncodedCondition(tuple(map(repeat, context.tokens)), tuple(map(repeat, context.centers)),
                            repeat(context.gap_embedding), repeat(context.direction), kv,
                            repeat(context.direction_embedding), repeat(context.direction_visible))


@torch.no_grad()
def sample_keypoints(model, condition, *, steps, noise=None, cache_kv=True, candidates=1):
    if type(steps) is not int or steps < 1:
        raise ValueError('sample steps must be positive')
    if type(candidates) is not int or candidates < 1:
        raise ValueError('candidates must be positive')
    device = condition['object_points'].device
    shape = (len(condition['object_points'])*candidates, *model.cfg.state_shape)
    state = torch.randn(shape, device=device) if noise is None else noise.float().clone()
    if state.shape != shape or not torch.isfinite(state).all():
        raise ValueError('invalid initial noise')
    with evaluation(model):
        context = model.encode(condition, cache_kv=cache_kv)
        context = repeat_context(context, candidates)
        for i in range(steps):
            a = torch.full((len(state),), i/steps, device=device)
            if model.method == 'fm':
                state = state + model(state, a, context).float()/steps
            else:
                b = torch.full_like(a, (i+1)/steps)
                state = model(state, a, context, b).float()
        if not torch.isfinite(state).all():
            raise FloatingPointError('nonfinite generated keypoints')
        return model.cfg.absolute_state(state)


def integrate_residual(flow, state, grasp, hidden, tokens, steps, cache_kv):
    features = flow.prepare(hidden, tokens, cache_kv)
    for i in range(steps):
        time = grasp.new_full((len(grasp),), i/steps)
        state = state + flow(state, time, grasp, features).float()/steps
    return state


@torch.no_grad()
def sample_residual(model, condition, *, steps, candidates=1, noise=None, cache_kv=True,
                    parallel_branches=True):
    if any(type(i) is not int or i < 1 for i in (steps, candidates)):
        raise ValueError('positive integer steps and candidates required')
    points = condition['object_points']
    shape = (len(points)*candidates, 3, 21, 3)
    if noise is None:
        noise = torch.randn(shape, device=points.device)
    if noise.shape != shape or not torch.isfinite(noise).all():
        raise ValueError('invalid initial noise')
    pre, grasp, squeeze = noise.float().unbind(1)
    with evaluation(model):
        context = repeat_context(model.encode(condition, cache_kv=cache_kv), candidates)
        n = model.cfg.grasp_steps
        for i in range(n):
            t = grasp.new_full((len(grasp),), i/n)
            grasp = grasp + model.grasp(grasp, t, context).float()/n
        hidden = model.grasp.features(grasp, grasp.new_ones(len(grasp)), context)
        args = (grasp, hidden, context.tokens[0], steps, cache_kv)
        if parallel_branches and grasp.is_cuda:
            # Both branches read the same completed anchor and hidden features.
            # All side-stream use finishes before the caller can recycle those tensors.
            current = torch.cuda.current_stream(grasp.device)
            side = torch.cuda.Stream(device=grasp.device)
            side.wait_stream(current)
            try:
                with torch.cuda.stream(side):
                    squeeze = integrate_residual(model.squeeze, squeeze, *args)
                pre = integrate_residual(model.pregrasp, pre, *args)
            finally:
                current.wait_stream(side)
            squeeze.record_stream(current)
        else:
            pre = integrate_residual(model.pregrasp, pre, *args)
            squeeze = integrate_residual(model.squeeze, squeeze, *args)
    poses = torch.stack((grasp + pre, grasp, grasp + squeeze), dim=1)
    if not torch.isfinite(poses).all():
        raise FloatingPointError('nonfinite frozen residual output')
    return poses


def sample_model(model, condition, *, steps=None, candidates=1, **options):
    # Families register the corresponding sampler in their construction contract.
    from ..models.registry import model_branch

    branch = model_branch(model.cfg.family)
    if steps is None:
        steps = branch.default_steps[model.method]
    return branch.sample(model, condition, steps=steps, candidates=candidates, **options)
