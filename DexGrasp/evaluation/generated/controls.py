"""Trace an actual predicted squeeze through the public actuator control path."""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from DexGrasp.artifacts import recorded_path
from DexGrasp.envs.dexgraspbench import build_replay, load_backend, load_config
from DexGrasp.evaluation.frozen import save


def audit(bundle, output, workspace):
    plan = json.loads((bundle/'protocol.json').read_text())
    dataset = recorded_path(plan['dataset'])
    spec = json.loads((dataset/'hand/hand_spec.json').read_text())
    with np.load(output/'ik/A1.npz') as ik:
        all_q = ik['qpos']
        idx = int(np.flatnonzero(((all_q[:,2,7:] > ik['upper'] + .05) |
                                  (all_q[:,2,7:] < ik['lower'] - .05)).any(axis=1))[0])
        q = all_q[idx].copy()
        row = int(ik['rows'][idx])
    obs = np.load(dataset/'observation_index.npy', mmap_mode='r')[row]
    rec = json.loads((bundle/'scenes.json').read_text())[str(obs)]
    path = Path(rec['path'])
    scene = np.load(path, allow_pickle=True).item()
    obj = scene['scene'][scene['task']['obj_name']]
    info = json.loads((path.parent/obj['info_path']).read_text())
    bench = workspace/'reference/DexGraspBench'
    cfg = load_config(bench)
    scale = float(obj['scale'][0])
    density = cfg.task.obj_mass / (info['mass']/(info['density']*info['scale']**3)*scale**3)
    replay = build_replay(load_backend(bench), Path(rec['mesh']).parents[1], scale, density,
                          workspace/'data/2026-11-13/simulation_assets/hand/sharpa_v2/right_kp.xml', cfg, obj['pose'])
    sim = replay.mj_ho
    m, d = sim.model, sim.data
    hand_joints = [i for i in range(m.njnt) if 7 <= m.jnt_qposadr[i] < 29]
    names = [m.joint(i).name.removeprefix(sim.hand_prefix) for i in hand_joints]
    q[:,7:] = q[:,7:][:,[spec['joint_order'].index(n) for n in names]]
    raw = sim._qpos2ctrl(q[2])
    lo, hi = m.actuator_ctrlrange.T
    j = int(np.argmax(abs(raw - np.clip(raw, lo, hi))))
    assert not m.actuator_ctrllimited.any() and m.actuator_forcelimited.all()
    assert m.jnt_limited[hand_joints].all()
    sim.reset_pose_qpos(q[0], obj['pose'])
    np.testing.assert_allclose(d.qpos[7:29], q[0,7:], rtol=0, atol=1e-12)
    # Audit scheme C at the actuator boundary with an intentionally raw target.
    # The policy can alter the command and is tested independently in replay.
    sim.control_hand_with_interp(q[0],q[1],closed_loop=False)
    sim.control_hand_with_interp(q[1],q[2],closed_loop=False)
    np.testing.assert_allclose(d.ctrl, raw, atol=1e-12)
    mujoco.mj_fwdActuation(m, d)
    lower, upper = m.actuator_forcerange.T
    assert np.all((d.actuator_force >= lower) & (d.actuator_force <= upper))
    save(output/'control_audit.json', dict(model='A1', stage='squeeze', candidate_index=idx,
         frozen_row=row, actuator=m.actuator(j).name, raw_target_rad=float(raw[j]),
         minimum_rad=float(lo[j]), maximum_rad=float(hi[j]), effective_target_rad=float(d.ctrl[j]),
         torque_nm=float(d.actuator_force[j]), torque_limit_nm=float(upper[j]),
         torque_limited_actuators=int(m.actuator_forcelimited.sum()), actuators=m.nu,
         limited_finger_joints=int(m.jnt_limited[hand_joints].sum()),
         raw_ctrl_preserved=True, mujoco=mujoco.__version__))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    audit(a.bundle,a.output,Path(__file__).resolve().parents[4])
