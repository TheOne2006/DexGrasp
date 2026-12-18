"""Paired fixed-force and force-ramp replay of native Floating model endpoints."""
from dataclasses import asdict

import mujoco
import numpy as np

from DexGrasp.data.generation.floating.recovery import simulation_fault
from DexGrasp.envs.dexonomy.stages.floating_force_ramp import (
    AXIS_ORDER, DirectionResult, GRAVITY_M_S2, LAST_STEP, PHYSICS_DT_S,
    PROTOCOL_VERSION, SAMPLE_EVERY_STEPS, SECONDS_TO_MG, fixed_force_directions,
    observe_boundary, softmin_score,
)

FIXED = 'six_direction_stability/v1'


def fixed_verdict(axes):
    flags = [axes.get(axis, {}).get('passes') for axis in AXIS_ORDER]
    if False in flags:
        return False
    return True if all(value is True for value in flags) else None


def check_state(data):
    if data.warning.number.any() or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise FloatingPointError('invalid native MuJoCo state')


def native_direction(host, endpoints, protocol, index, *, closed_loop=None):
    from DexGrasp.envs.closed_loop.replay import for_host
    from DexGrasp.envs.dexonomy.stages.three_pose_control import three_pose_controls
    from DexGrasp.envs.dexonomy.util.np_util import np_get_delta_pose

    model, data = host._model, host._data
    host.reset_qpos(endpoints[0])
    reference = host.get_active_obj_pose().copy()
    body = host._obj_active_bodyid
    direction = fixed_force_directions(reference[3:])[index]
    force = direction.astype(float) * model.body_subtreemass[body] * GRAVITY_M_S2
    targets = three_pose_controls(endpoints)
    policy = for_host(host, endpoints[0], len(targets), closed_loop=closed_loop)
    for target in targets:
        host.set_ctrl(policy.step(target) if policy is not None else target)
        mujoco.mj_step(model, data, nstep=5)
        check_state(data)
    if protocol == FIXED:
        data.xfrc_applied[body, :3] = force
        data.xfrc_applied[body, 3:] = np.cross(data.subtree_com[body] - data.xipos[body], force)
        for _ in range(10):
            mujoco.mj_step(model, data, nstep=50)
            check_state(data)
            distance, angle = np_get_delta_pose(reference, host.get_active_obj_pose())
            if distance >= .05 or angle >= 15:
                return dict(passes=False)
        return dict(passes=True)

    start = model.jnt_qposadr[model.body_jntadr[body]]
    for tick in range(LAST_STEP + 1):
        if tick:
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            data.qfrc_applied[:] = 0
            mujoco.mj_applyFT(model, data, force * (tick * PHYSICS_DT_S / SECONDS_TO_MG),
                              np.zeros(3), data.subtree_com[body], body, data.qfrc_applied)
            mujoco.mj_step(model, data)
        if tick % SAMPLE_EVERY_STEPS == 0:
            check_state(data)
            pose = data.qpos[start:start + 7]
            distance = np.linalg.norm(pose[:3] - reference[:3])
            q, initial = pose[3:], reference[3:]
            cosine = abs(q @ initial) / (np.linalg.norm(q) * np.linalg.norm(initial))
            angle = 2 * np.arccos(np.clip(cosine, 0, 1))
            result = observe_boundary(tick, distance, angle)
            if result is not None:
                return asdict(result)
    raise RuntimeError('force ramp ended without a result')


def gpu_rows(inputs, cfg, protocol, limit):
    from DexGrasp.data.generation.floating.worker import clear_device
    from DexGrasp.envs.dexonomy.stages.three_pose_eval import evaluate_endpoints

    try:
        rows, _ = evaluate_endpoints(inputs, cfg, protocol, limit)
        return rows
    except RuntimeError as exc:
        if not simulation_fault(exc):
            raise
        error = str(exc)
    clear_device()
    if len(inputs) == 1 and limit == 1:
        return {inputs[0][0]: dict(error=error)}
    middle = (len(inputs) + 1) // 2
    rows = {}
    for part in (inputs[:middle], inputs[middle:]):
        if part:
            rows.update(gpu_rows(part, cfg, protocol, max(1, min(limit // 2, 6 * len(part)))))
    return rows


def evaluate_object(inputs, cfg, host, limit):
    from DexGrasp.data.generation.floating.worker import clear_device

    results = {}
    for protocol in (FIXED, PROTOCOL_VERSION):
        rows = gpu_rows(inputs, cfg, protocol, limit)
        for key, _, endpoints in inputs:
            raw = rows[key]
            directions = raw.get('directions') or {}
            if protocol == FIXED:
                directions = {axis: item for axis, item in zip(AXIS_ORDER, directions)}
            axes = {}
            for index, axis in enumerate(AXIS_ORDER):
                item = directions.get(axis, {})
                measured = item.get('passes') if protocol == FIXED else item.get('load_mg')
                if measured is not None:
                    axes[axis] = dict(item, backend='gpu')
                    continue
                gpu_error = item.get('error') or raw.get('error') or 'missing_direction'
                try:
                    recovered = native_direction(host, endpoints, protocol, index)
                except (FloatingPointError, mujoco.FatalError) as exc:
                    recovered = (dict(passes=None, error=str(exc)) if protocol == FIXED else
                                 asdict(DirectionResult('UNKNOWN', 0, None, error=str(exc))))
                axes[axis] = dict(recovered, backend='cpu', gpu_error=gpu_error)
            result = results.setdefault(key, {})
            if protocol == FIXED:
                result['fixed'] = dict(passes=fixed_verdict(axes), directions=axes)
            else:
                loads = {axis: DirectionResult(**{field: item.get(field) for field in
                         DirectionResult.__dataclass_fields__}) for axis, item in axes.items()}
                result['ramp'] = dict(score=softmin_score(loads), directions=axes)
        clear_device()
    return results
