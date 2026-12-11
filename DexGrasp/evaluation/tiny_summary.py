"""Aggregate selected Tiny candidates across one model and one frozen plan."""
import argparse
import json
from pathlib import Path

import numpy as np

from DexGrasp.artifacts import sha256


def summarize(root, plan_path, indices=None):
    with np.load(plan_path) as plan:
        objects, random_ids = plan['object_id'], plan['random_id']
    indices = list(range(len(objects))) if indices is None else list(indices)
    if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= len(objects) for i in indices):
        raise ValueError('Expected distinct object indices from the plan')
    digest = sha256(plan_path)
    signature = None
    statistics = {policy: dict(candidates=0, successes=0, unknown=0, conditions=0,
                               successful_conditions=0, unknown_conditions=0, scores=[])
                  for policy in ('random10', 'cnf10')}
    for index in indices:
        path = root / f'{index:03d}'
        report = json.loads((path/'results.json').read_text())
        identity = report['identity']
        if (identity['index'] != index or identity['object_id'] != str(objects[index]) or identity['plan'] != digest
                or report['inputs_sha256'] != sha256(path/'inputs.npz')):
            raise ValueError(f'Mismatched Tiny inputs at {path}')
        common = {k:v for k,v in identity.items() if k not in ('index', 'object_id', 'scene_sha256')}
        # Paired replays bind each object's original generation, not a single run-wide file.
        if 'generated_source_inputs_sha256' in common:
            source = common.pop('generated_source_inputs_sha256')
            if not isinstance(source, str) or len(source) != 64 or any(c not in '0123456789abcdef' for c in source):
                raise ValueError(f'Invalid source input hash at {path}')
            common['paired_generation'] = True
        if signature is not None and common != signature:
            raise ValueError(f'Mixed Tiny run identities at {path}')
        signature = common
        with np.load(path/'inputs.npz') as inputs:
            random, top = inputs['random'], inputs['top']
            scores = inputs['scores']
            if (random.shape != (36, 10) or any(len(set(row)) != 10 for row in random) or
                    np.any((random < 0) | (random >= 100)) or scores.shape != (36, 100) or not np.isfinite(scores).all() or
                    not np.array_equal(random, random_ids[index]) or
                    not np.array_equal(top, np.argsort(-scores, axis=1, kind='stable')[:, :10])):
                raise ValueError(f'Invalid Tiny selection at {path}')
            ids = [tuple(pair) for pair in inputs['ids']]
            valid = dict(zip(ids, inputs['valid'], strict=True))
        selected = {(index*36 + c, j) for c in range(36) for j in np.union1d(random[c], top[c])}
        if set(ids) != selected or len(ids) != len(selected):
            raise ValueError(f'Invalid Tiny candidate IDs at {path}')
        rows = report['rows']
        if set(rows) != {f'{c}/{j}' for (c,j), usable in valid.items() if usable}:
            raise ValueError(f'Missing or extra Tiny physics results at {path}')
        missing = {f'{c}/{j}' for (c,j), usable in valid.items() if not usable}
        v2 = identity.get('schema') in ('tiny-floating-gpu/v2', 'tiny-tabletop-gpu/v2')
        if v2 and set(report.get('ik_unknown', {})) != missing:
            raise ValueError(f'Mismatched Tiny IK unknowns at {path}')
        for policy, selection in (('random10', random), ('cnf10', top)):
            stats = statistics[policy]
            for c, chosen in enumerate(selection, index*36):
                flags = []
                for j in chosen:
                    row = rows.get(f'{c}/{j}')
                    flags.append(row['fixed']['passes'] if row is not None else (None if v2 else False))
                    if row and row['ramp']['score'] is not None:
                        score = row['ramp']['score']
                        if not np.isfinite(score):
                            raise ValueError(f'Nonfinite S at {path}')
                        stats['scores'].append(score)
                stats['candidates'] += len(flags)
                stats['successes'] += flags.count(True)
                stats['unknown'] += flags.count(None)
                stats['conditions'] += 1
                stats['successful_conditions'] += True in flags
                stats['unknown_conditions'] += True not in flags and None in flags
    for stats in statistics.values():
        values = stats.pop('scores')
        stats.update(gsr=stats['successes']/stats['candidates'],
                     osr_at_10=stats['successful_conditions']/stats['conditions'],
                     s_scorable=len(values), s_scorable_fraction=len(values)/stats['candidates'],
                     s_median=float(np.median(values)) if values else None)
    return dict(identity=signature, objects=len(indices), policies=statistics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--objects', type=int, nargs='+', help='Explicit subset for a partial-run report')
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.plan, args.objects), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
