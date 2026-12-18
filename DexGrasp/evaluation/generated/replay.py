"""Replay every finite three-stage candidate using the public DexGraspBench evaluator."""
import argparse
from collections import defaultdict
from collections import deque
import fcntl
import inspect
import json
import os
import traceback
from pathlib import Path
import subprocess
import time

import mujoco
import numpy as np
from DexGrasp.envs.sharpa_control import CONTROL_POLICY
from DexGrasp.envs.closed_loop import enabled, mode

from DexGrasp.artifacts import recorded_path, sha256 as digest
from DexGrasp.envs.dexgraspbench import (
    build_replay, extra_workspace_backend, load_backend, load_config, shared_prefix_backend,
)
from DexGrasp.evaluation.frozen import save


def read(path):
    return json.loads(path.read_bytes())


def controller_identity():
    """Prepare once before forking and bind replay/resume to the feedback implementation."""
    if not enabled():
        return dict(grasp_control=mode(), controller={})
    from DexGrasp.envs.closed_loop.cpu import prepare
    prepare()
    folder = Path(__file__).resolve().parents[2] / 'envs/closed_loop'
    return dict(grasp_control=mode(),
                controller={p.name:digest(p) for p in sorted(folder.iterdir())
                            if p.suffix in ('.py', '.cpp', '.h')})


def replay_scene(job, larger_workspace=False, input_hashes=(), *, force_threads=1):
    scene_id, obs_id, indices = job
    dst = chunks / f'{scene_id:05d}.npz'
    if dst.is_file():
        with np.load(dst) as part:
            assert np.array_equal(part['indices'], indices) and str(part['identity']) == identity
        return len(indices)
    rec = scenes[str(obs_id)]
    scene_path = Path(rec['path'])
    scene = np.load(scene_path, allow_pickle=True).item()
    obj = scene['scene'][scene['task']['obj_name']]
    mesh = (scene_path.parent / obj['file_path']).resolve()
    assert mesh == Path(rec['mesh']).resolve()
    info = read(scene_path.parent / obj['info_path'])
    scale = float(obj['scale'][0])
    assert np.allclose(obj['scale'], scale)
    density = cfg.task.obj_mass / (info['mass'] / (info['density'] * info['scale']**3) * scale**3)
    factory = extra_workspace_backend(backend) if larger_workspace else backend
    replay = build_replay(shared_prefix_backend(factory, force_threads), mesh.parents[1], scale, density, hand_xml, cfg, obj['pose'])
    sim = replay.mj_ho
    model = sim.model
    joint_names = [model.joint(i).name.removeprefix(sim.hand_prefix)
                   for i in range(model.njnt) if 7 <= model.jnt_qposadr[i] < 29]
    assert len(joint_names) == 22 and set(joint_names) == set(spec_order)
    order = [spec_order.index(name) for name in joint_names]
    assert model.opt.timestep == .004
    passed = np.zeros((len(groups), len(indices)), dtype=bool)
    warned = np.zeros_like(passed)
    missing = np.zeros_like(passed)
    exceptions = np.zeros_like(passed)
    messages = []
    saturated = np.zeros((len(groups), len(indices), 3), dtype=bool)
    # Report nominal position excursions even with overdrive enabled.
    lo, hi = model.actuator_ctrlrange.T
    for m, g in enumerate(groups):
        for col, idx in enumerate(indices):
            q = poses[g][idx].copy()
            if not np.isfinite(q).all():
                missing[m, col] = True
                continue
            q[:, 7:] = q[:, 7:][:, order]
            cmd = np.stack([sim._qpos2ctrl(frame) for frame in q])
            saturated[m, col] = ((cmd < lo) | (cmd > hi)).any(axis=1)
            replay.grasp_data.update(pregrasp_qpos=q[0], grasp_qpos=q[1], squeeze_qpos=q[2])
            try:
                ok, _, _ = replay._eval_simulate_under_extforce()
            except (mujoco.FatalError, FloatingPointError) as exc:
                exceptions[m,col] = True
                messages.append((g,int(idx),str(exc)))
                continue
            warned[m, col] = bool(sim.data.warning.number.any())
            if not np.isfinite(sim.data.qpos).all():
                exceptions[m,col] = True
                messages.append((g,int(idx),'nonfinite simulator state'))
                continue
            passed[m, col] = bool(ok)
    temp = dst.with_suffix('.partial')
    with temp.open('wb') as f:
        np.savez(f, indices=indices, passed=passed, missing=missing, warnings=warned,
                 outside_ctrlrange=saturated, identity=identity, larger_workspace=larger_workspace,
                 exceptions=exceptions, exception_messages=json.dumps(messages), input_hashes=np.asarray(input_hashes))
    temp.replace(dst)
    return len(indices)


def main():
    global chunks, identity, poses, scenes, backend, cfg, groups, hand_xml, spec_order
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--workers', type=int, required=True)
    p.add_argument('--force-threads', type=int, choices=range(1, 7), default=1,
                   help='CPU threads per scene worker for six independent force directions')
    p.add_argument('--lane', type=int, default=0)
    p.add_argument('--lanes', type=int, default=1)
    p.add_argument('--weights', type=str, help='Comma-separated relative CPU capacity per lane')
    args = p.parse_args()
    if not 0 <= args.lane < args.lanes:
        p.error('lane must be in [0, lanes)')
    bundle, out = args.bundle.resolve(), args.output.resolve()
    workspace = Path(__file__).resolve().parents[4]
    bench = workspace / 'reference/DexGraspBench'
    hand_xml = workspace / 'data/2026-11-13/simulation_assets/hand/sharpa_v2/right_kp.xml'
    ready = read(out/'ik/ready.json')
    if ready.get('control_policy') != CONTROL_POLICY:
        raise ValueError('Regenerate IK inputs with the current Sharpa control policy')
    protocol = read(bundle/'protocol.json')
    assert ready['plan_sha256'] == digest(bundle/'paired.npz') == protocol['suites']['paired']['sha256']
    from DexGrasp.envs.runtime import check_cpu_runtime
    check_cpu_runtime()
    groups = ready['groups']
    with np.load(bundle/'paired.npz') as plan:
        rows = np.repeat(plan['row'], ready.get('topk',1))
    poses = {}
    for g in groups:
        part = out/'ik'/(g+'.npz')
        assert digest(part) == ready['output_sha256'][g]
        with np.load(part) as a:
            np.testing.assert_array_equal(rows, a['rows'])
            poses[g] = a['qpos']
    dataset = recorded_path(protocol['dataset'])
    assert digest(dataset/'packed.json') == protocol['packed_sha256']
    spec_order = read(dataset/'hand/hand_spec.json')['joint_order']
    observations = np.load(dataset/'observation_index.npy', mmap_mode='r')[rows]
    scenes = read(bundle/'scenes.json')
    by_scene = defaultdict(list)
    for i, obs in enumerate(observations):
        by_scene[scenes[str(obs)]['path']].append(i)
    jobs = [(j, int(observations[ii[0]]), np.asarray(ii)) for j, ii in enumerate(by_scene.values())]
    backend, cfg = load_backend(bench), load_config(bench)
    defaults = inspect.signature(backend[1].control_hand_with_interp).parameters
    assert (defaults['step_outer'].default, defaults['step_inner'].default) == (10, 10)
    paths = ['src/task/eval_func/fc_mocap.py', 'src/task/eval_func/base.py', 'src/util/hand_util.py',
             'src/util/rot_util.py', 'config/task/eval.yaml']
    weights = list(map(int,args.weights.split(','))) if args.weights else [1]*args.lanes
    assert len(weights)==args.lanes and min(weights)>0
    identity_data = dict(control_policy=CONTROL_POLICY, **controller_identity(),
                         ik=digest(out/'ik/ready.json'), scenes=digest(bundle/'scenes.json'),
                         groups=groups, rows=len(rows), jobs=len(jobs), hand=digest(hand_xml),
                         mujoco=mujoco.__version__, numpy=np.__version__, bench_commit=subprocess.check_output(
                             ['git','-C',str(bench),'rev-parse','HEAD'],text=True).strip(),
                         source={f:digest(bench/f) for f in paths}, driver=digest(Path(__file__)),
                         adapter=digest(Path(inspect.getfile(build_replay))),
                         seconds_per_segment=0.4, force_threads=args.force_threads, lanes=args.lanes, weights=weights)
    chunks = out/'scenes'
    chunks.mkdir(parents=True, exist_ok=True)
    receipt = out/'replay_protocol.json'
    with (out/'protocol.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            assert read(receipt) == identity_data
        else:
            save(receipt, identity_data)
    identity = digest(receipt)
    with (out/f'lane-{args.lane}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Fixed scene hashes spread dense geometries across heterogeneous CPU hosts.
        bucket = np.random.default_rng(112503).permutation(len(jobs)) % sum(weights)
        start_slot, stop_slot = sum(weights[:args.lane]), sum(weights[:args.lane+1])
        lane_jobs = [job for j,job in enumerate(jobs) if start_slot <= bucket[j] < stop_slot]
        # Spread expensive scenes across workers and start all models together.
        lane_jobs.sort(key=lambda job: -len(job[2]))
        completed = 0
        start = time.monotonic()
        remaining = deque((job, False) for job in lane_jobs)
        children = {}
        failed = []
        n = 0
        while remaining or children:
            while remaining and len(children) < args.workers:
                job, larger_workspace = remaining.popleft()
                pid = os.fork()
                if pid == 0:
                    try:
                        replay_scene(job, larger_workspace, force_threads=args.force_threads)
                    except BaseException:
                        traceback.print_exc()
                        os._exit(1)
                    os._exit(0)
                children[pid] = (job, larger_workspace)
            pid, status = os.wait()
            job, larger_workspace = children.pop(pid)
            if status != 0:
                code = os.waitstatus_to_exitcode(status)
                if code == -11 and not larger_workspace:
                    print('retry with additional arena', job[0], flush=True)
                    remaining.appendleft((job, True))
                    continue
                failed.append((job[0], code))
                print('scene error', failed[-1], flush=True)
                continue
            n += 1
            completed += len(job[2]) * len(groups)
            if n == 1 or n % 40 == 0 or n == len(lane_jobs):
                print(f'{n}/{len(lane_jobs)} scenes; {completed} outcomes; {time.monotonic()-start:.1f}s', flush=True)
        if failed:
            save(out/f'errors-{args.lane}.json', failed)
            raise RuntimeError(f'{len(failed)} scenes require recovery')
        save(out/f'lane-{args.lane}.json', dict(identity=identity, outcomes=completed))


if __name__ == '__main__':
    main()
