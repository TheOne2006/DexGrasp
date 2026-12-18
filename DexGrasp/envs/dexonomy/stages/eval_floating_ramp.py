"""Evaluate independent direction worlds against the first-boundary protocol."""
from dataclasses import asdict

import numpy as np
import mujoco_warp as mjw
import warp as wp

from DexGrasp.envs.closed_loop import enabled
from DexGrasp.envs.dexonomy.stages.eval_force_closure_warp import _controls_for_worlds
from DexGrasp.envs.dexonomy.stages.floating_force_ramp import (
    AXIS_ORDER, LAST_STEP, PHYSICS_DT_S, SECONDS_TO_MG, DirectionResult,
    fixed_force_directions, softmin_score,
)
from DexGrasp.envs.dexonomy.stages.three_pose_control import three_pose_controls
from DexGrasp.envs.dexonomy.physics.eval_workspace import eval_allocation
from DexGrasp.envs.dexonomy.physics.fc_execution import capture_graph, checked_steps, launch_graph
from DexGrasp.envs.dexonomy.physics.mujoco_warp_env import (MuJoCoWarpAllocationError, check_warp_allocation)
from DexGrasp.envs.dexonomy.physics.mujoco_warp_resident_env import ResidentRefinementBatch
from DexGrasp.envs.dexonomy.physics.warp_refinement_kernels import copy_world_array
from DexGrasp.envs.dexonomy.physics.warp_stability_kernels import advance_clock, remember_errors
from DexGrasp.envs.dexonomy.physics.warp_force_ramp import apply_load, observe


class InvalidPreamble(RuntimeError):
    def __init__(self, bad, steps):
        super().__init__("Invalid simulation during three-pose replay")
        self.bad = bad
        self.steps = steps


def evaluate_worlds(worlds, batcher):
    """worlds holds (candidate ID, scene path, three endpoints, direction index)."""
    bank = batcher.model_bank
    envs = [batcher.environments[path][1] for _, path, _, _ in worlds]
    lookup = {id(host): i for i, host in enumerate(bank.hosts)}
    packed = bank.bind([lookup[id(env)] for env in envs])
    model = packed.warp_model
    allocation = eval_allocation(packed.carrier_model, {
        k: int(batcher.cfg.get("eval_" + k, 0)) for k in ("njmax", "nconmax", "nccdmax")
    }, 1)
    count = len(worlds)
    data = mjw.make_data(packed.carrier_model, nworld=count, **allocation)
    packed.initialize_data(data)
    qpos, bodies, starts, references, loads = [], [], [], [], []
    commands = {}
    for (identity, _, endpoints, axis), env in zip(worlds, envs):
        native = env._model
        body = env._obj_active_bodyid
        joint = native.body_jntadr[body]
        if native.jnt_type[joint] != 0 or native.body_parentid[body] != 0 or native.body_jntnum[body] != 1:
            raise ValueError("Expected a free rigid object")
        if not np.isclose(native.opt.timestep, PHYSICS_DT_S, atol=1e-12, rtol=0):
            raise ValueError("Scene timestep differs from ramp protocol")
        ref = env.get_active_obj_pose().copy()
        direction = fixed_force_directions(ref[3:])[axis]
        loads.append(direction * float(native.body_subtreemass[body]) * 9.8)
        bodies.append(body)
        references.append(ref)
        starts.append(int(native.jnt_qposadr[joint]))
        qpos.append(np.r_[endpoints[0], env._obj_init_qpos])
        if identity not in commands:
            targets = np.vstack([endpoints[0], three_pose_controls(endpoints)])
            commands[identity] = _controls_for_worlds(env, targets)
    controls = [commands[world[0]] for world in worlds]
    tracks = [np.stack(parts, axis=1) for parts in zip(*controls)]
    def set_target(tick):
        for dest, track in zip((data.ctrl, data.mocap_pos, data.mocap_quat), tracks):
            dest.assign(track[tick])
    data.qpos.assign(np.asarray(qpos, np.float32))
    data.eq_active.assign(np.stack([env._model.eq_active0 for env in envs]))
    set_target(0)
    data.qfrc_applied.zero_()
    data.xfrc_applied.zero_()
    data.overflow.zero_()
    mjw.forward(model, data)
    check_warp_allocation(data, mjw.OverflowType, context="ramp initial forward")
    safe = {name: wp.clone(getattr(data, name)) for name in ResidentRefinementBatch.STATE}
    active = wp.ones(count, dtype=int)
    retired = wp.zeros(count, dtype=int)
    errors = wp.zeros(count, dtype=int)
    placeholder_errors = wp.zeros(count, dtype=int)
    clock = wp.zeros(1, dtype=int)
    steps = wp.zeros(count, dtype=int)
    reasons = wp.zeros(count, dtype=int)
    grasp = None
    if enabled():
        from DexGrasp.envs.dexonomy.physics.warp_grasp import GraspGraph
        # Upload the complete schedule once. Each force direction remains an
        # independent world with its own pressure integrators and contact state.
        ctrl, pos, quat = tracks
        source = (
            wp.array(np.ascontiguousarray(ctrl[1:].transpose(1, 0, 2)), dtype=float),
            wp.array(np.ascontiguousarray(pos[1:, :, 0].transpose(1, 0, 2)), dtype=wp.vec3),
            wp.array(np.ascontiguousarray(quat[1:, :, 0].transpose(1, 0, 2)), dtype=wp.quat),
        )
        grasp = GraspGraph(packed, data, wp.full(count, 25, dtype=int), tracks=source)
    preamble = capture_graph(lambda: checked_steps(model, data, 1, active, errors))
    for tick in range(1, 26):
        if grasp is None:
            set_target(tick)
        else:
            grasp.launch()
        launch_graph(preamble, 5)
        if tick % 5 == 0:
            flags = errors.numpy()
            if np.any(flags & ~(536870912 | int(mjw.OverflowType.EPA_HORIZON))):
                raise MuJoCoWarpAllocationError("Ramp preamble shared capacity", {
                    "allocation_overflow_flags":flags.tolist()})
            if flags.any():
                raise InvalidPreamble({i:int(flags[i]) for i in np.flatnonzero(flags)}, count*tick*5)
    if grasp is not None:
        grasp.check()
    bodies = wp.array(bodies, dtype=int)
    starts = wp.array(starts, dtype=int)
    refs = wp.array(np.asarray(references, np.float32), dtype=float)
    vectors = wp.array(np.asarray(loads, np.float32), dtype=wp.vec3)
    obs_inputs = [clock, active, retired, errors, starts, refs, data.qpos, steps, reasons]
    wp.launch(observe, count, inputs=obs_inputs)
    def advance():
        wp.launch(advance_clock, 1, inputs=[clock])
        for name, snapshot in safe.items():
            copy_world_array(retired, snapshot, getattr(data, name))
        mjw.kinematics(model, data)
        mjw.com_pos(model, data)
        data.qfrc_applied.zero_()
        data.xfrc_applied.zero_()
        wp.launch(apply_load, count, inputs=[clock, active, bodies, vectors, data.subtree_com,
                                            data.xipos, data.xfrc_applied])
        mjw.xfrc_accumulate(model, data, data.qfrc_applied)
        data.xfrc_applied.zero_()
        checked_steps(model, data, 1, active, errors)
        wp.launch(remember_errors, count, inputs=[retired, data.overflow,
                  int(mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS),
                  data.qpos,
                  data.qvel, placeholder_errors])
        wp.launch(observe, count, inputs=obs_inputs)
    graph = capture_graph(advance)
    launched = 0
    while launched < LAST_STEP and active.numpy().any():
        launch_graph(graph, 25)
        launched += 25
    flags = errors.numpy()
    placeholder_flags = placeholder_errors.numpy()
    if np.any(placeholder_flags) or np.any(flags & ~(536870912 | int(mjw.OverflowType.EPA_HORIZON))):
        raise MuJoCoWarpAllocationError("Ramp shared allocation or placeholder failed", {
            "allocation_overflow_flags": flags.tolist(), "placeholder_flags": placeholder_flags.tolist()})
    results = {}
    for (identity, _, _, axis), code, step, flag in zip(worlds, reasons.numpy(), steps.numpy(), flags):
        step = int(step)
        if code == -1:
            row = DirectionResult("UNKNOWN", step, None, error=f"simulation_flags_{flag}" if flag else "invalid_pose")
        elif code == 4:
            row = DirectionResult("RIGHT_CENSORED", step, 16.)
        elif code in (1, 2, 3):
            row = DirectionResult("CROSSED", step, step * PHYSICS_DT_S / SECONDS_TO_MG,
                                  ("TRANSLATION", "ROTATION", "BOTH")[code-1])
        else:
            raise RuntimeError("Incomplete force ramp")
        results[identity, AXIS_ORDER[axis]] = row
    return results, count * (125 + launched)


def evaluate_direction_batch(chunk, batcher):
    completed = {}
    pending = list(chunk)
    work = 0
    while pending:
        try:
            measured, steps = evaluate_worlds(pending, batcher)
        except InvalidPreamble as error:
            for i, flag in error.bad.items():
                identity, _, _, axis = pending[i]
                completed[identity, AXIS_ORDER[axis]] = DirectionResult(
                    "UNKNOWN", 0, None, error=f"preamble_flags_{flag}")
            work += error.steps
            pending = [row for i,row in enumerate(pending) if i not in error.bad]
        else:
            completed.update(measured)
            work += steps
            break
    return completed, work


def evaluate_quality(inputs, batcher, world_limit):
    worlds = [(identity, path, controls, axis) for identity, path, controls in inputs
              for axis in range(len(AXIS_ORDER))]
    results = {}
    launched = 0
    from .world_batches import capacity_batches
    for _, (batch, work) in capacity_batches(worlds, world_limit, lambda chunk: evaluate_direction_batch(chunk, batcher)):
        results.update(batch)
        launched += work
    scores = {}
    for identity, _, _ in inputs:
        axes = {axis: results[identity, axis] for axis in AXIS_ORDER}
        scores[identity] = dict(score=softmin_score(axes), directions={
            axis: asdict(row) for axis, row in axes.items()})
    return scores, launched
