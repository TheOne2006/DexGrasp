"""Checkpoint lift states and independent load results for multi-pose scene tasks."""
from dataclasses import asdict
from omegaconf import OmegaConf

from DexGrasp.envs.dexonomy.stages.floating_force_ramp import AXIS_ORDER, DirectionResult
from DexGrasp.envs.tabletop import quality
from DexGrasp.envs.tabletop.warp import WarpFactory
from ..floating.recovery import isolate_batches, pack, simulation_fault, unpack
from ..floating.worker import clear_device, make_bank


def evaluate(scene, recipe, journal, limit, options):
    state = journal.state
    rows = state['rows']
    ids = [key for key,row in rows.items() if row['controls'] is not None]
    if not ids:
        return
    cfg = OmegaConf.create(recipe['eval_config'])
    hosts = make_bank(lambda: [quality.gravity_host(p['scene'],cfg.hand.xml_path) for p in scene['poses']])
    lookup = {p['official_pose_index']:i for i,p in enumerate(scene['poses'])}
    indices = {k:lookup[rows[k]['official_pose_index']] for k in ids}
    factory = make_bank(lambda: WarpFactory(hosts, capacities={k:int(cfg.get('eval_'+k,0))
                                                             for k in ('njmax','nconmax','nccdmax')}))
    stored = state.setdefault('lift_snapshots',{})
    def reset():
        factory.release_execution()
        clear_device()
    def save_lift(keys, answer):
        lifts, snapshots = answer
        for key in keys:
            rows[key]['eval'] = dict(lift=lifts[key], directions={}, score=None)
        stored.update({k:pack(v) for k,v in snapshots.items()})
        journal.save()
    def unknown_lift(key, reason):
        rows[key]['eval'] = dict(lift=dict(status='UNKNOWN',reason=reason), directions={}, score=None)
        journal.save()
    def save_axes(worlds, answers):
        for (key,axis),value in answers.items():
            rows[key]['eval']['directions'][axis] = value
        journal.save()
    def unknown_axis(world, reason):
        key, axis = world
        rows[key]['eval']['directions'][AXIS_ORDER[axis]] = asdict(DirectionResult('UNKNOWN',0,None,error=reason['message']))
        journal.save()
    try:
        isolate_batches([k for k in ids if not rows[k]['eval']], limit,
                        lambda keys: quality.lift(keys,rows,indices,hosts,factory,options['pregrasp_penetration_m']),
                        simulation_fault,reset,save_lift,unknown_lift)
        saved = unpack(stored)
        worlds = [(k,i) for k in ids if rows[k]['eval']['lift']['status']=='LIFTED'
                  for i,axis in enumerate(AXIS_ORDER) if axis not in rows[k]['eval']['directions']]
        isolate_batches(worlds,limit,lambda group:quality.ramps(group,rows,saved,indices,hosts,factory),
                        simulation_fault,reset,save_axes,unknown_axis)
        for key in ids:
            row = rows[key]['eval']
            row['score'] = quality.score(row)
        journal.save()
    finally:
        factory.release_execution()
