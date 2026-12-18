"""Guarded microbatch benchmark of production three-pose evaluation entry points."""
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def inputs(cfg):
    samples = cfg['samples']
    rows = []
    with Path(cfg['inputs']).open() as stream:
        for item in csv.DictReader(stream):
            with np.load(item['ik']) as ik:
                for j in np.flatnonzero(ik['valid'])[:cfg.get('per_scene', 24)]:
                    rows.append((f"{item['index']}/{j}", item['scene'], ik['q'][j]))
                    if len(rows) == samples:
                        return rows
    raise ValueError("Not enough valid poses")


def floating(rows, hand, phase, limit):
    from omegaconf import OmegaConf
    from DexGrasp.envs.dexonomy.stages.floating_force_ramp import PROTOCOL_VERSION
    from DexGrasp.envs.dexonomy.stages.three_pose_eval import evaluate_endpoints
    cfg = OmegaConf.create(dict(warp_device='cuda:0', obj_mass=.1, hand=dict(xml_path=hand),
                                op=dict(miu_coef=[.6, .02], hard=False, noslip_iterations=0,
                                        trans_thre=.05, rot_thre=15, skip_pregrasp=False)))
    protocol = {"stability": "six_direction_stability/v1", "ramp": PROTOCOL_VERSION}[phase]
    result, steps = evaluate_endpoints(rows, cfg, protocol, limit)
    if len(result) != len(rows) or any(v.get('status') == 'UNKNOWN' for v in result.values()):
        raise RuntimeError("Missing physics result")
    return result, steps


def main():
    from DexGrasp.envs.runtime import inspect_runtime
    import warp as wp
    inspect_runtime(gpu=True)
    from .benchmark_protocols import production, tabletop
    from DexGrasp.envs.closed_loop.gpu import Controller
    from unittest.mock import patch
    original_check = Controller.check
    stats = []

    def monitor(self):
        record = original_check(self)
        stats.append(record)
        return record

    cfg = json.loads(Path(sys.argv[1]).read_bytes())
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=False)
    rows = [] if set(cfg["phases"]) <= {"tabletop", "refined_production"} else inputs(cfg)
    for phase in cfg['phases']:
        for i in range(cfg['repeats'] + 1):
            modes = cfg['modes'] if i % 2 == 0 else cfg['modes'][::-1]
            for variant in modes:
                stats.clear()
                os.environ['DEXGRASP_GRASP_CONTROL'] = variant
                wp.synchronize_device('cuda:0')
                start = perf_counter()
                with patch.object(Controller, "check", monitor):
                    if phase == "refined_production":
                        from .benchmark_protocols import refined_production
                        result, steps = refined_production(cfg)
                    elif phase == "production":
                        result, steps = production(cfg, rows)
                    elif phase == "tabletop":
                        result, steps = tabletop(cfg)
                    else:
                        result, steps = floating(rows, cfg['hand'], phase, cfg.get('world_limit', 6 * len(rows)))
                wp.synchronize_device('cuda:0')
                elapsed = perf_counter() - start
                key = f"{phase}-{variant}-{i}"
                record = dict(key=key, seconds=elapsed, samples=len(result), steps=steps,
                              grasps_s=len(result)/elapsed, warmup=i == 0, feedback=stats.copy())
                if bool(stats) != (variant == 'closed'):
                    raise AssertionError('Feedback dispatch disagrees with requested mode')
                print('BENCH', record, flush=True)
                (out/(key+'.json')).write_text(json.dumps(dict(record=record, results=result),
                    default=lambda x: x.tolist(), allow_nan=False))


if __name__ == "__main__":
    main()
