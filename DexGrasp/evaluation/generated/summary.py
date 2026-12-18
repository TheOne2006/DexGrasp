"""Audit row-level coverage and publish the paired IK, force and object metrics."""
import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from DexGrasp.artifacts import sha256 as digest
from DexGrasp.evaluation.frozen import save

STAGES = ('pregrasp', 'grasp', 'squeeze')
ORDER = ('A1', 'A2', 'B1', 'B2', 'C1', 'C2', 'D1', 'D2', 'G7', 'G7_GT', 'GT')


def summarize(root):
    protocol = json.loads((root/'replay_protocol.json').read_text())
    ik = json.loads((root/'ik/ready.json').read_text())
    if 'ik' in protocol:
        assert protocol['ik'] == digest(root/'ik/ready.json')
    else:
        assert protocol['plan_sha256'] == ik['plan_sha256']
        assert protocol['baseline'] == json.loads((root.parent/'verified.json').read_text())['protocol']
    groups = ik['groups']
    ident = digest(root/'replay_protocol.json')
    k = ik.get('topk', 1)
    n = protocol['rows']
    passed = np.zeros((len(groups), n), bool)
    missing = np.zeros_like(passed)
    warnings = np.zeros_like(passed)
    abnormal = np.zeros_like(passed)
    arena_scenes = []
    clipped = np.zeros((*passed.shape, 3), bool)
    seen = np.zeros(n, dtype=int)
    def read_part(j):
        with np.load(root/'scenes'/f'{j:05d}.npz') as part:
            assert str(part['identity']) == ident
            if k > 1:
                expected = [ik['block_sha256'][f'ik-blocks/{g}/{j//16*16:06d}.npz'] for g in groups]
                np.testing.assert_array_equal(part['input_hashes'], expected)
                np.testing.assert_array_equal(part['indices'], np.arange(j*10,j*10+10))
            values = {key:part[key] for key in ('indices','passed','missing','warnings','outside_ctrlrange')}
            values['exceptions'] = part['exceptions'] if 'exceptions' in part else np.zeros_like(values['passed'])
            return j,values,bool(part['larger_workspace']) if 'larger_workspace' in part else False
    with ThreadPoolExecutor(16) as pool:
        for j,part,larger_workspace in pool.map(read_part,range(protocol['jobs'])):
            if larger_workspace:arena_scenes.append(j)
            ix = part['indices']
            assert len(ix) and np.all((ix >= 0) & (ix < n))
            np.add.at(seen, ix, 1)
            for dest, key in ((passed,'passed'), (missing,'missing'), (warnings,'warnings'),
                              (clipped,'outside_ctrlrange'), (abnormal,'exceptions')):
                assert part[key].shape == dest[:,ix].shape
                dest[:,ix] = part[key]
    np.testing.assert_array_equal(seen, np.ones(n))
    result = {}
    for m, g in enumerate(groups):
        f = root/'ik'/(g+'.npz')
        assert digest(f) == ik['output_sha256'][g]
        with np.load(f) as data:
            poses, errors = data['qpos'], data['max_mm']
            joints, units = poses[:,:,7:], data['units']
            original_rows = data['rows']
            status = data['status'] if 'status' in data else np.where(np.isfinite(errors), 0, 1)
            selected = data['selected_id'] if k > 1 else None
            valid = np.isfinite(poses).all(axis=-1) & np.isfinite(errors)
            good = valid & (errors <= 5)
            lo, hi = data['lower'], data['upper']
            # The existing hand adapter uses 1e-6 rad for float32 source labels.
            outside = ((joints < lo - 1e-6) | (joints > hi + 1e-6)).any(axis=-1) & valid
            raw_outside = ((joints < lo) | (joints > hi)).any(axis=-1) & valid
        np.testing.assert_array_equal(missing[m], ~valid.all(axis=1))
        np.testing.assert_array_equal(status == 0, valid)
        assert not np.any(passed[m] & (missing[m] | abnormal[m]))
        condition_ids, counts_cond=np.unique(original_rows,return_counts=True)
        assert len(condition_ids)==10390 and np.all(counts_cond==k)
        if k>1:
            def verify_rank(lo):
                rpath=root/'rank'/g/f'{lo:06d}.npz'
                assert digest(rpath)==ik['rank_sha256'][str(rpath.relative_to(root))]
                with np.load(rpath) as z:
                    row=z['row'];order=np.argsort(-z['score'],axis=1,kind='stable')
                    assert np.isfinite(z['score']).all() and order.shape==(len(row),100)
                    np.testing.assert_array_equal(z['rank'],np.argsort(order,axis=1)+1)
                    np.testing.assert_array_equal(z['candidate_id'],np.arange(100))
                    np.testing.assert_array_equal(z['noise_seed'],112503000000+100*row[:,None]+np.arange(100))
                    np.testing.assert_array_equal(z['selected_id'],order[:,:10])
                    sl=slice(lo*k,(lo+len(row))*k)
                    np.testing.assert_array_equal(original_rows[sl],np.repeat(row,k))
                    np.testing.assert_array_equal(selected[sl],order[:,:k].ravel())
            with ThreadPoolExecutor(12) as pool:list(pool.map(verify_rank,range(0,len(condition_ids),16)))
        ids, counts = np.unique(units, return_counts=True)
        assert np.all(counts == 10*k)
        row = dict(model=g, source=g, candidates=n, objects=len(ids))
        for j, label in enumerate(STAGES):
            row.update({label+'_fit':int(good[:,j].sum()), label+'_outside':int(outside[:,j].sum()),
                        label+'_outside_strict':int(raw_outside[:,j].sum()),
                        label+'_missing':int((~valid[:,j]).sum()),
                        label+'_actuator_target_outside':int(clipped[m,:,j].sum())})
        row.update(all_three_fit=int(good.all(axis=1).sum()), six_force_pass=int(passed[m].sum()),
                   objects_pass=len(np.unique(units[passed[m]])), missing_candidates=int(missing[m].sum()),
                   simulator_warnings=int(warnings[m].sum()), replay_exceptions=int(abnormal[m].sum()),
                   missing_solution_candidates=int((status==1).any(axis=1).sum()),
                   nonfinite_solution_candidates=int((status==2).any(axis=1).sum()),
                   fit_and_force=int((good.all(axis=1) & passed[m]).sum()),
                   conditions=len(condition_ids), conditions_pass=len(np.unique(original_rows[passed[m]])))
        result[g] = row
    for alias, g in ik['aliases'].items():
        result[alias] = dict(result[g], model=alias)
    rows = [result[g] for g in ORDER if g in result]
    tmp = root/'metrics.csv.partial'
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    tmp.replace(root/'metrics.csv')
    np.savez_compressed(root/'outcomes.npz', groups=groups, passed=passed, missing=missing,
                        warnings=warnings, exceptions=abnormal, outside_ctrlrange=clipped)
    save(root/'verified.json', dict(protocol=ident, grasp_control=protocol.get('grasp_control', 'open'),
         distinct_rows=n, scenes=protocol['jobs'],
         actual_replays=int((~missing).sum()), larger_arena_scenes=arena_scenes,
         generation_pool=100 if k>1 else 1, retained_per_condition=k, groups=groups, aliases=ik['aliases'],
         metrics_sha256=digest(root/'metrics.csv'), outcomes_sha256=digest(root/'outcomes.npz')))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    for record in summarize(p.parse_args().output):
        print(record)
