"""Tiny Tabletop replay at pose000, using production lift and world-axis ramps."""
from dataclasses import asdict

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from DexGrasp.data.generation.floating.recovery import isolate_batches, simulation_fault
from DexGrasp.data.generation.floating.worker import clear_device
from DexGrasp.envs.dexonomy.stages.floating_force_ramp import AXIS_ORDER, DirectionResult
from . import pose_quality25 as quality
from DexGrasp.envs.tabletop.protocol import CpuBatch, DIRECTIONS, STATE, snapshot
from DexGrasp.envs.tabletop.warp import WarpFactory
from DexGrasp.geometry.mesh import load_mesh, sample_observation
from DexGrasp.evaluation.tiny_physics import fixed_verdict


def observation(target, raw, origin, rotation, half_width, rng):
    """Sample a square patch of the real support plane around the projected object."""
    plane, = [p for p in raw['scene'].values() if p['type'] == 'plane']
    pose = np.asarray(plane.get('pose', [0,0,0,1,0,0,0]))
    axes = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
    normal = axes[:,2]
    center = origin - normal * np.dot(origin-pose[:3], normal)
    corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) * half_width
    local = ((center-origin) + corners @ axes[:,:2].T) @ rotation
    return sample_observation(target, (local, np.array([[0,1,2],[0,2,3]])), rng)


def prepare_scene(path, hand_xml, object_id, expected_pose, seed, needs_scene, half_width):
    host = quality.gravity_host(path, hand_xml)
    raw = host.tabletop_scene
    if raw['task']['obj_name'] != object_id or raw['scene_id'] != f'{object_id}/scale011_pose000':
        raise ValueError(f'Tiny tabletop scene does not match frozen object and pose: {path}')
    obj = raw['scene'][object_id]
    pose = np.asarray(obj['pose'])
    if not np.allclose(pose, expected_pose, atol=1e-7, rtol=0) or not np.allclose(obj['scale'], .11):
        raise ValueError(f'Tiny tabletop pose or scale differs from frozen assets: {path}')
    geometry = None
    if needs_scene:
        vertices, faces = load_mesh(obj['file_path'])
        world = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
        cloud = observation((vertices * obj['scale'], faces), raw, pose[:3], world,
                            half_width, np.random.default_rng(seed))
        geometry = cloud['scene_points'], cloud['scene_mask']
    return host, geometry


class NativeBatch(CpuBatch):
    def contact_counts(self):
        return self.flags

    def force_ramp(self, directions):
        tick = 0
        def advance():
            nonlocal tick
            for _ in range(5):
                tick += 1
                for env in self.envs:
                    mujoco.mj_kinematics(env._model, env._data)
                    mujoco.mj_comPos(env._model, env._data)
                self.force(np.asarray(directions) * (tick * .004 / .25))
                self.step(1, contact=True)
        return advance


def native_snapshot(host, saved):
    """Continue a single-scene Warp lift on CPU from the measured integration state."""
    if saved['backend'] == NativeBatch.backend:
        return saved
    data = mujoco.MjData(host._model)
    fields = saved['fields']
    data.time = float(np.asarray(fields['time']).item())
    for name in ('qpos', 'qvel', 'ctrl', 'act', 'eq_active', 'mocap_pos', 'mocap_quat',
                 'history', 'userdata', 'qacc_warmstart'):
        target = getattr(data, name)
        if target.size:
            target[:] = np.asarray(fields[name]).reshape(target.shape)
    mujoco.mj_forward(host._model, data)
    data.qacc_warmstart[:] = fields['qacc_warmstart']
    return snapshot(host.tabletop_identity, saved['candidate_id'], NativeBatch.backend,
                    {name: getattr(data, name) for name in STATE}, saved['hold_target'],
                    saved['initial_table_contacts'])


def fixed_axes(worlds, rows, saved, indices, hosts, factory):
    keys = [key for key, axis in worlds]
    batch = factory(hosts, [indices[key] for key in keys], snapshots=[saved[key] for key in keys],
                    candidate_ids=keys)
    reference = np.array([rows[key]['eval']['lift']['squeeze_relative_pose'] for key in keys])
    batch.force([DIRECTIONS[axis] for key, axis in worlds])
    passed = np.ones(len(keys), dtype=bool)
    for _ in range(10):
        batch.step(50)
        distance, angle = quality.error(reference, quality.relative_pose(batch.qpos()))
        passed &= (distance < .05) & (angle < 15.)
    return {(key, AXIS_ORDER[axis]): {'passes': bool(ok)} for (key, axis), ok in zip(worlds, passed)}


def native_fault(exc):
    return (isinstance(exc, (FloatingPointError, mujoco.FatalError)) or
            str(exc).startswith(('non-finite simulation', 'MuJoCo warning:', 'non-finite snapshot')))


def evaluate_tabletop(inputs, cfg, host, limit, *, on_measurements=None, binding=None, trace=None):
    hosts = [host] if binding is None else binding[0]
    rows = {key: {'controls': dict(zip(('pregrasp', 'grasp', 'squeeze'), q, strict=True))}
            for key, _, q in inputs}
    indices = dict.fromkeys(rows, 0) if binding is None else binding[1]
    trace('prepare',list(rows))
    factory = WarpFactory(hosts, capacities={k: int(cfg.get('eval_' + k, 0))
                                            for k in ('njmax', 'nconmax', 'nccdmax')})
    saved, native = {}, {}
    results = {key: {'fixed': {'directions': {}}, 'ramp': {'directions': {}}} for key in rows}

    def reset():
        factory.release_execution()
        clear_device()

    def lift(keys, backend):
        trace('precheck',keys)
        quality.trace25=trace
        return quality.lift(keys, rows, indices, hosts, backend, .002)

    def record_lifts(keys, answer):
        lifts, snapshots = answer
        saved.update(snapshots)
        for key in keys:
            rows[key]['eval'] = {'lift': lifts[key]}
            results[key]['lift'] = lifts[key]
        if on_measurements is not None:
            on_measurements('lift', lifts)

    def recover_lift(key, reason):
        try:
            lifts, snapshots = lift([key], NativeBatch)
        except (ValueError, RuntimeError, FloatingPointError, mujoco.FatalError) as exc:
            if not native_fault(exc):
                raise
            lifts, snapshots = {key: dict(status='UNKNOWN', error=str(exc))}, {}
        lifts[key].update(backend='cpu', gpu_error=reason['message'])
        record_lifts([key], (lifts, snapshots))
        native.update(snapshots)

    def fault(exc):
        if native_fault(exc):
            return dict(message=str(exc))
        return simulation_fault(exc)

    try:
        isolate_batches(list(rows), limit, lambda keys: lift(keys, factory), fault, reset, record_lifts, recover_lift)
        worlds = [(key, axis) for key in saved for axis in range(6)]
        for protocol, simulate in (('fixed', fixed_axes), ('ramp', quality.ramps)):
            def call(group):
                trace(protocol,group)
                return simulate(group, rows, saved, indices, hosts, factory)
            def record_axes(group, answer, backend='gpu'):
                for key, axis in group:
                    name = AXIS_ORDER[axis]
                    results[key][protocol]['directions'][name] = dict(answer[key, name], backend=backend)
                if on_measurements is not None:
                    on_measurements(protocol, [dict(id=key, axis=AXIS_ORDER[axis],
                        result=results[key][protocol]['directions'][AXIS_ORDER[axis]]) for key, axis in group])

            def recover_axis(world, reason=None):
                key, axis = world
                if key not in native:
                    native[key] = native_snapshot(hosts[indices[key]], saved[key])
                try:
                    answer = simulate([world], rows, native, indices, hosts, NativeBatch)
                except (ValueError, RuntimeError, FloatingPointError, mujoco.FatalError) as exc:
                    if not native_fault(exc):
                        raise
                    missing = (dict(passes=None, error=str(exc)) if protocol == 'fixed' else
                               asdict(DirectionResult('UNKNOWN', 0, None, error=str(exc))))
                    answer = {(key, AXIS_ORDER[axis]): missing}
                if reason:
                    answer[key, AXIS_ORDER[axis]]['gpu_error'] = reason['message']
                record_axes([world], answer, 'cpu')

            gpu_worlds = []
            for world in worlds:
                if saved[world[0]]['backend'] == NativeBatch.backend:
                    recover_axis(world)
                else:
                    gpu_worlds.append(world)
            isolate_batches(gpu_worlds, limit, call,
                            fault, reset, record_axes, recover_axis)

        for result in results.values():
            status = result['lift']['status']
            axes = result['fixed']['directions']
            result['fixed']['passes'] = False if status in ('FAILED', 'INVALID') else fixed_verdict(axes)
            ramps = result['ramp']['directions']
            # Tiny reports S only after six measured ramps, including fixed-force failures.
            result['ramp']['score'] = (quality.score({'lift': result['lift'], 'directions': ramps})
                                       if len(ramps) == 6 else None)
        trace('done',[])
        return results
    finally:
        reset()
