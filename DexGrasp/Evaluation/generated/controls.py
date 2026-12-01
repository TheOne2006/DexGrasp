"""Trace an actual predicted squeeze through the public actuator control path."""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from DexGrasp.artifacts import recorded_path
from DexGrasp.simulation.dexgraspbench import build_replay, load_backend, load_config
from DexGrasp.Evaluation.frozen import save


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
    limited = m.actuator_ctrllimited.astype(bool)
    clipped = np.where(limited, np.clip(raw,lo,hi), raw)
    j = int(np.argmax(abs(raw-clipped)))
    assert limited[j] and abs(raw[j]-clipped[j]) > .01
    sim.reset_pose_qpos(q[0], obj['pose'])
    np.testing.assert_allclose(d.qpos[7:29], q[0,7:], rtol=0, atol=1e-12)
    sim.control_hand_with_interp(q[0],q[1])
    sim.control_hand_with_interp(q[1],q[2])
    np.testing.assert_allclose(d.ctrl, raw, atol=1e-12)
    def force(ctrl):
        d.ctrl[:] = ctrl
        mujoco.mj_fwdActuation(m,d)
        return d.actuator_force.copy()
    flags = int(m.opt.disableflags)
    bit = int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL)
    assert flags & bit == 0
    a, b = force(raw), force(clipped)
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
    try:
        m.opt.disableflags = flags | bit
        c = force(raw)
    finally:
        m.opt.disableflags = flags
    assert abs(a[j]-c[j]) > 1e-6
    save(output/'control_audit.json', dict(model='A1', stage='squeeze', candidate_index=idx,
         frozen_row=row, actuator=m.actuator(j).name, raw_target_rad=float(raw[j]),
         minimum_rad=float(lo[j]), maximum_rad=float(hi[j]), effective_target_rad=float(clipped[j]),
         force_with_engine_clamp=float(a[j]), force_with_manual_clip=float(b[j]),
         force_with_clamp_disabled_for_probe_only=float(c[j]), limited_actuators=int(limited.sum()),
         actuators=m.nu, limited_finger_joints=int(m.jnt_limited[hand_joints].sum()),
         raw_ctrl_preserved=True, mujoco=mujoco.__version__))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    audit(a.bundle,a.output,Path(__file__).resolve().parents[4])
