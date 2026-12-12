"""Straight-path FM and finite-interval distillation of frozen teacher ODE trajectories."""
import torch
from DexGrasp.inference.sampling import evaluation


def fm_pair(clean, *, noise=None, time=None):
    noise = torch.randn_like(clean) if noise is None else noise
    generated_time = time is None
    if generated_time:
        time = torch.rand(len(clean), device=clean.device)
    if noise.shape != clean.shape or time.shape != (len(clean),):
        raise ValueError('FM noise/time shape mismatch')
    if not generated_time and not ((time >= 0) & (time <= 1)).all():
        raise ValueError('FM time outside [0,1]')
    weight = time.view(-1, *([1] * (clean.ndim - 1)))
    return (1-weight)*noise + weight*clean, time, clean-noise


def draw_grasp_modes(reference, sampling='legacy'):
    # Bit 0 exposes wrist direction, bit 1 exposes H32. Every row retains its object.
    if sampling == 'uniform':
        return torch.randint(4, (len(reference),), device=reference.device)
    if sampling != 'legacy':
        raise ValueError('unknown grasp condition sampling policy')
    # Three equally likely draws for object only, one for each other mode.
    return (torch.randint(6, (len(reference),), device=reference.device) - 2).clamp_min_(0)


def fm_loss(model, batch, *, grasp_condition_sampling='legacy', failure_frames=None):
    if model.method != 'fm':
        raise ValueError('fm_loss requires an FM model')
    if hasattr(model, 'training_loss'):
        return model.training_loss(batch)
    clean = batch['keypoints_gt']
    if hasattr(model.cfg, 'training_state'):
        clean = model.cfg.training_state(clean)
    state, time, target = fm_pair(clean)
    condition = batch['condition']
    if model.training and getattr(model.cfg, 'optional_grasp_conditions', False) and 'grasp_condition_mode' not in condition:
        condition = {**condition, 'grasp_condition_mode': draw_grasp_modes(clean, grasp_condition_sampling)}
    context = model.encode(condition)
    if getattr(model.cfg, 'loop_deep_supervision', False):
        predictions = model(state, time, context, all_loops=True)
        errors = [(p.float() - target.float()).square().mean() for p in predictions]
        # Normalize Final + Mean to the single-exit FM loss scale used by A1.
        return 0.5 * (errors[-1] + torch.stack(errors[:-1]).mean())
    prediction = model(state, time, context)
    if failure_frames is not None:
        failure_frames.append(dict(state=state.detach(), time=time.detach(), target=target.detach(),
                                   prediction=prediction.detach()))
    return (prediction.float()-target.float()).square().mean()


@torch.no_grad()
def ode_trajectory(model, condition, noise, *, steps, solver='euler', cache_kv=True):
    if model.method != 'fm' or type(steps) is not int or steps < 1 or solver not in ('euler', 'heun'):
        raise ValueError('FM teacher, positive steps and euler/heun solver required')
    with evaluation(model):
        context = model.encode(condition, cache_kv=cache_kv)
        state = noise.float().clone()
        states = [state]
        for i in range(steps):
            start = torch.full((len(state),), i/steps, device=state.device)
            velocity = model(state, start, context).float()
            proposed = state + velocity/steps
            if solver == 'heun':
                end = torch.full_like(start, (i+1)/steps)
                velocity_end = model(proposed, end, context).float()
                proposed = state + (velocity+velocity_end)/(2*steps)
            state = proposed
            states.append(state)
        trajectory = torch.stack(states, 1)
        if not torch.isfinite(trajectory).all():
            raise FloatingPointError('teacher produced nonfinite trajectory')
        return trajectory


def interval_pairs(trajectory, full_interval_probability=0.5):
    """Both endpoints always come from one trajectory/condition; includes exact (0,1)."""
    b, time_count = trajectory.shape[:2]
    steps = time_count-1
    if steps < 1 or not 0 < full_interval_probability <= 1:
        raise ValueError('invalid trajectory or full-interval probability')
    # Uniform choice among unordered distinct grid-index pairs.
    a = torch.randint(0, time_count, (b,), device=trajectory.device)
    other = torch.randint(0, steps, (b,), device=trajectory.device)
    other = other + (other >= a)
    start, end = torch.minimum(a, other), torch.maximum(a, other)
    full = torch.rand(b, device=trajectory.device) < full_interval_probability
    start = torch.where(full, 0, start)
    end = torch.where(full, steps, end)
    rows = torch.arange(b, device=trajectory.device)
    return trajectory[rows, start].detach(), trajectory[rows, end].detach(), start.float()/steps, end.float()/steps


def flowmap_loss(student, teacher, batch, *, steps=32, solver='heun', full_interval_probability=0.5):
    if student.method != 'flowmap' or teacher.method != 'fm' or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError('FlowMap requires a student and fully frozen FM teacher')
    # No dependence on the paired ground-truth endpoint: supervision is the actual teacher trajectory.
    noise = torch.randn(len(batch['keypoints_gt']), *student.cfg.state_shape, device=batch['keypoints_gt'].device)
    trajectory = ode_trajectory(teacher, batch['condition'], noise, steps=steps, solver=solver)
    state_a, state_b, a, b = interval_pairs(trajectory, full_interval_probability)
    predicted = student(state_a, a, student.encode(batch['condition']), b)
    return (predicted.float()-state_b.float()).square().mean()
