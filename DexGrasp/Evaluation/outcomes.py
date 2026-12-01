"""Join geometric diagnostics and physical verdicts by candidate identity."""
import json
from pathlib import Path
import numpy as np
from DexGrasp.geometry.frames import STAGE_ORDER
from DexGrasp.artifacts import sha256


def evaluate(decoded, *, gap_tolerance_m=0.005, direction_tolerance_deg=10., verdicts=None):
    if gap_tolerance_m <= 0 or not 0 < direction_tolerance_deg <= 180:
        raise ValueError('invalid evaluation tolerances')
    rows = [json.loads(line) for line in Path(decoded).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('empty decoded candidate file')
    identities = {(r['sample_index'], r['candidate_index']) for r in rows}
    if len(identities) != len(rows):
        raise ValueError('duplicate decoded candidate identity')
    by_id = {}
    if verdicts:
        decoded_hash = sha256(decoded)
        for line in Path(verdicts).read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            key = item['sample_index'], item['candidate_index']
            if key in by_id or key not in identities:
                raise ValueError('duplicate or unknown evaluator candidate')
            if not item.get('protocol_version') or not item.get('evaluator'):
                raise ValueError('external verdicts need evaluator and protocol_version')
            if item.get('decoded_sha256') != decoded_hash:
                raise ValueError('external verdicts belong to a different decoded candidate file')
            if type(item.get('collision_free')) is not bool or type(item.get('physical_success')) is not bool:
                raise ValueError('external collision/physics results must be booleans')
            by_id[key] = item
    gaps, angles, geometric, verified, physical, measured = [], [], 0, 0, 0, 0
    for row in rows:
        gap = row.get('palm_gap_error_m')
        angle = row.get('direction_error_deg')
        if row.get('palm_gap_valid') and gap is not None and np.isfinite(gap):
            gaps.append(float(gap)*1000)
        if angle is not None and np.isfinite(angle):
            angles.append(float(angle))
        ok = (row.get('ik_success') is True and row.get('joint_limits_valid') is True
              and row.get('palm_gap_valid') is True and gap is not None and gap <= gap_tolerance_m
              and angle is not None and angle <= direction_tolerance_deg)
        geometric += int(ok)
        verdict = by_id.get((row['sample_index'], row['candidate_index']))
        if verdict:
            measured += 1
            physical += int(verdict['physical_success'])
            verified += int(ok and verdict['collision_free'] and verdict['physical_success'])
    n = len(rows)
    stage_metrics = {}
    if 'stages' in rows[0]:
        for metric, key in [('raw_direction_pass_rate', 'raw_direction_error_deg'),
                            ('decoded_direction_pass_rate', 'direction_error_deg')]:
            stage_metrics[metric] = sum(r.get(key) is not None and r[key] <= direction_tolerance_deg for r in rows) / n
        if all('fit_5mm' in r['stages'][stage] for r in rows for stage in STAGE_ORDER):
            stage_metrics['stage_fit_5mm_rate'] = {
                stage: sum(r['stages'][stage]['fit_5mm'] for r in rows) / n for stage in STAGE_ORDER
            }
            stage_metrics['all_three_fit_5mm_rate'] = sum(
                all(r['stages'][stage]['fit_5mm'] for stage in STAGE_ORDER) for r in rows
            ) / n
        stage_metrics['stage_ik_success_rate'] = {
            stage: sum(r['stages'][stage]['ik_success'] for r in rows) / n for stage in STAGE_ORDER
        }
    return dict(candidates=n, **stage_metrics, gap_tolerance_m=gap_tolerance_m, direction_tolerance_deg=direction_tolerance_deg,
                gap_measurement_coverage=len(gaps)/n, gap_error_mm_quantiles=
                dict(zip(('p50', 'p90', 'p95'), np.quantile(gaps, [.5, .9, .95]).tolist())) if gaps else None,
                direction_error_deg_mean=float(np.mean(angles)) if angles else None,
                geometric_condition_pass_rate=geometric/n, physics_evaluation_coverage=measured/n,
                physical_success_rate=physical/n if measured == n else None,
                joint_success_rate=verified/n if measured == n else None,
                verified_joint_success_count=verified,
                note='Invalid gap/IK candidates stay in the denominator. Unmeasured physics is not success.')
