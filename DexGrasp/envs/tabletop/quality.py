"""Tabletop lift then six world-axis load ramps, relative to the squeezed hand."""
from dataclasses import asdict

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from DexGrasp.envs.closed_loop import enabled
from DexGrasp.envs.dexonomy.stages.floating_force_ramp import (
    AXIS_ORDER, LAST_STEP, DirectionResult, softmin_score)
from DexGrasp.envs.dexonomy.stages.three_pose_control import three_pose_controls
from .protocol import DIRECTIONS, make_host, model_identity, slide_plan, snapshot


def gravity_host(path, hand_xml):
    host = make_host(path, hand_xml)
    for opt in (host._model.opt, host._spec.option):
        opt.disableflags = int(opt.disableflags) & ~int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)
        opt.gravity[:] = [0.,0.,-9.8]
    if not np.isclose(host._model.opt.timestep,.004,rtol=0,atol=1e-12):
        raise ValueError('Tabletop quality requires a 4 ms timestep')
    host.tabletop_identity.update(protocol='tabletop-squeeze-relative/v1', model_sha256=model_identity(host._model))
    return host


def relative_pose(qpos):
    hand, obj = qpos[:,:7], qpos[:,-7:]
    wrist = Rotation.from_quat(hand[:,3:], scalar_first=True).inv()
    rot = wrist * Rotation.from_quat(obj[:,3:], scalar_first=True)
    return np.column_stack((wrist.apply(obj[:,:3]-hand[:,:3]), rot.as_quat(scalar_first=True)))


def error(reference, current):
    translation = np.linalg.norm(current[:,:3]-reference[:,:3], axis=1)
    dot = abs(np.sum(current[:,3:] * reference[:,3:], axis=1))
    rotation = np.degrees(2*np.arccos(np.clip(dot,0.,1.)))
    return translation, rotation


def penetration(host, q):
    data = host._data
    mujoco.mj_resetData(host._model,data)
    data.qpos[:] = np.r_[q,host._obj_init_qpos]
    host.set_ctrl(q)
    mujoco.mj_forward(host._model,data)
    depth, link = 0., None
    for contact in data.contact:
        a,b = contact.geom
        ca,cb = host.tabletop_categories[[a,b]]
        if {ca,cb} == {1,3} and -contact.dist > depth:
            depth = float(-contact.dist)
            link = host._model.body(host._model.geom_bodyid[a if ca == 3 else b]).name
    return depth, link


def lift(keys, rows, indices, hosts, factory, threshold):
    result, pending, starts, plans = {}, [], [], []
    for key in keys:
        host = hosts[indices[key]]
        controls = rows[key]['controls']
        endpoints = np.array([controls[s] for s in ('pregrasp','grasp','squeeze')])
        depth, link = penetration(host, endpoints[0])
        result[key] = dict(pregrasp_penetration_m=depth, deepest_link=link)
        if depth > threshold:
            result[key].update(status='INVALID',reason='pregrasp_hand_table_penetration')
            continue
        plan = slide_plan(host, {s+'_qpos': np.asarray(q) for s,q in controls.items()})
        close = three_pose_controls(endpoints)
        plans.append((close, np.concatenate(plan['segments'][plan['lift_start']:]), plan['hold_target']))
        starts.append(endpoints[0])
        pending.append(key)
    if not pending:
        return result, {}
    batch = factory(hosts, [indices[k] for k in pending], starts=starts)
    feedback = enabled()
    if feedback:
        batch.begin_grasp(len(plans[0][0]))
    for targets in zip(*(p[0] for p in plans),strict=True):
        batch.control(targets)
        batch.step(5,contact=True)
    closing = batch.contact_counts()[:,1]
    baseline = relative_pose(batch.qpos())
    peak_d = np.zeros(len(pending))
    peak_a = np.zeros(len(pending))
    def observe():
        distance, angle = error(baseline, relative_pose(batch.qpos()))
        np.maximum(peak_d,distance,out=peak_d)
        np.maximum(peak_a,angle,out=peak_a)
    for targets in zip(*(p[1] for p in plans),strict=True):
        if feedback:
            batch.control(targets, lift=True)
        else:
            batch.control(targets)
        batch.step(5,contact=True)
        observe()
    for _ in range(10):  # Original 50-step terminal hold, observed at 20 ms intervals.
        batch.step(5,contact=True)
        observe()
    flags = batch.end_contacts(0.)
    states = batch.states()
    holds = batch.hold_targets() if feedback else [plan[2] for plan in plans]
    saved = {}
    for i,key in enumerate(pending):
        row = result[key]
        row.update(closing_hand_table_contacts=int(closing[i]), squeeze_relative_pose=baseline[i].tolist(),
                   lift_max_translation_m=float(peak_d[i]), lift_max_rotation_deg=float(peak_a[i]),
                   terminal_object_table_contacts=int(flags[i,0]))
        if peak_d[i] >= .05 or peak_a[i] >= 15. or flags[i,0]:
            row.update(status='FAILED', reason='relative_boundary' if peak_d[i]>=.05 or peak_a[i]>=15. else 'on_table')
        else:
            row.update(status='LIFTED')
            saved[key] = snapshot(hosts[indices[key]].tabletop_identity,key,batch.backend,states[i],holds[i],flags[i])
    return result, saved


def ramps(worlds, rows, saved, indices, hosts, factory):
    keys = [key for key,_ in worlds]
    batch = factory(hosts,[indices[k] for k in keys], snapshots=[saved[k] for k in keys],candidate_ids=keys)
    baseline = np.array([rows[k]['eval']['lift']['squeeze_relative_pose'] for k in keys])
    direction = np.asarray([DIRECTIONS[axis] for _,axis in worlds])
    advance = batch.force_ramp(direction)
    measured = {}
    for step in range(5,LAST_STEP+1,5):
        advance()
        distance, angle = error(baseline,relative_pose(batch.qpos()))
        touched = batch.contact_counts()[:,0]
        for i,(key, axis) in enumerate(worlds):
            pair = (key, AXIS_ORDER[axis])
            if pair in measured:
                continue
            d,a = distance[i]>=.05, angle[i]>=15.
            if d or a:
                value = DirectionResult('CROSSED',step,step*.004/.25,'BOTH' if d and a else 'TRANSLATION' if d else 'ROTATION')
            elif step == LAST_STEP:
                value = DirectionResult('RIGHT_CENSORED',step,16.)
            else:
                continue
            measured[pair] = dict(**asdict(value), object_table_recontact=bool(touched[i]))
        if len(measured)==len(worlds):
            break
    return measured


def score(row):
    if row['lift']['status'] != 'LIFTED':
        return 0. if row['lift']['status']=='FAILED' else None
    return softmin_score({k:DirectionResult(**{f:v[f] for f in DirectionResult.__dataclass_fields__})
                          for k,v in row['directions'].items()})
