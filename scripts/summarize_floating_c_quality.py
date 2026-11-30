"""Summarize a complete local scan of frozen Floating C scene records."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from analyze_floating_c_quality import read, write


POOLS = ("all_scored", "global_top_half", "scene_top_half")
THRESHOLDS = (8, 10, 12)
QUANTILES = (0, .01, .05, .25, .5, .75, .9, .95, .99, 1)


def csv_rows(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stratum(scene):
    return scene["dataset"], scene["split"], scene["commit"][:7]


def score_stats(scores):
    values = np.quantile(scores, QUANTILES) if len(scores) else [None] * len(QUANTILES)
    return dict(zip((str(q) for q in QUANTILES), map(lambda x: float(x) if x is not None else None, values)))


def frequency(counts):
    total = sum(counts.values())
    known = total - counts.get("", 0)
    shares = [n / known for label, n in counts.items() if label and n > 0]
    entropy = -math.fsum(p * math.log(p) for p in shares) if shares else None
    return dict(total=total, unknown=counts.get("", 0), categories=len(shares), entropy_nats=entropy,
                effective_types=math.exp(entropy) if entropy is not None else None,
                counts={k: v for k, v in sorted(counts.items()) if v > 0},
                proportions={k: v / total for k, v in sorted(counts.items()) if v > 0} if total else {})


def scene_file(output, i):
    return output / "scan" / f"{i:06d}.npz"


def selection(scores, scene_order=None):
    # Rows within scenes are already in ascending candidate-ID order. Take
    # exactly ceil(n/2), using the first tied rows at the global boundary.
    values = scores[np.isfinite(scores)]
    retained = (len(values) + 1) // 2
    if not retained:
        raise ValueError("Frozen scan contains no scored attempt")
    split = len(values) - retained
    partition = np.partition(values, split)
    cutoff = float(partition[split])
    tie_remaining = retained - int(np.count_nonzero(values > cutoff))
    tied = int(np.count_nonzero(values == cutoff))
    memberships = [None] * len(scores)
    for i in range(len(scores)) if scene_order is None else scene_order:
        row = scores[i]
        all_scored = np.flatnonzero(np.isfinite(row))
        above = np.flatnonzero(row > cutoff)
        ties = np.flatnonzero(row == cutoff)[:tie_remaining]
        tie_remaining -= len(ties)
        local_rank = np.argsort(-row[all_scored], kind="stable")
        memberships[i] = tuple(a.astype(np.int32) for a in (
            all_scored, np.sort(np.concatenate((above, ties))),
            np.sort(all_scored[local_rank[:(len(all_scored) + 1) // 2]])))
    if tie_remaining:
        raise ValueError("Global selection failed to select its exact budget")
    return memberships, dict(score=cutoff, retained=retained, tied=tied,
                             retained_at_tie=retained - int(np.count_nonzero(values > cutoff)))


def count_group(indices, frozen, rows, scores, memberships, template_totals, group):
    scenes = frozen["scenes"]
    objects = lambda selected: len({(scenes[i]["dataset"], scenes[i]["object_id"]) for i in selected})
    parts = [scores[i][np.isfinite(scores[i])] for i in indices]
    pooled = np.concatenate(parts) if parts else np.empty(0)
    attempts = len(indices) * frozen["attempts_per_scene"]
    counts = dict(attempts=attempts, scored=len(pooled), unscored=attempts - len(pooled),
                  scored_rate=len(pooled) / attempts if attempts else None,
                  zero=int(np.count_nonzero(pooled == 0)), scenes=len(indices), objects=objects(indices),
                  quantiles=score_stats(pooled))
    counts["selection"] = {}
    for name in (*POOLS, *(f"S_ge_{t}" for t in THRESHOLDS)):
        hit = [i for i in indices if rows[i][name] > 0]
        counts["selection"][name] = dict(attempts=sum(rows[i][name] for i in hit),
                                         scenes=len(hit), objects=objects(hit))
    for pool_index, name in enumerate(POOLS):
        if pool_index == 0:
            counts["selection"][name]["S_quantiles"] = counts["quantiles"]
        else:
            selected_scores = np.concatenate([scores[i][memberships[i][pool_index]] for i in indices])
            counts["selection"][name]["S_quantiles"] = score_stats(selected_scores)
    counts["templates"] = {name: frequency(template_totals[group, name])
                            for name in ("all_attempts", *POOLS)}
    counts["missing"] = dict(template_totals[group, "missing"])
    hist, edges = np.histogram(pooled, bins=np.linspace(0, frozen["protocol"]["limit_mg"], 65))
    counts["histogram"] = dict(counts=hist.tolist(), edges=edges.tolist())
    return counts


def summarize(output):
    frozen, digest = read(output / "freeze.json")
    scenes = frozen["scenes"]
    scores = np.empty((len(scenes), frozen["attempts_per_scene"]))
    for i in range(len(scenes)):
        with np.load(scene_file(output, i), allow_pickle=False) as sample:
            if sample["freeze_sha"].item() != digest or sample["scene_id"].item() != scenes[i]["scene_id"]:
                raise ValueError(f"Stale scan shard: {i}")
            scores[i] = sample["S"]

    scene_order = sorted(range(len(scenes)), key=lambda i:
                         f"{scenes[i]['dataset']}/{scenes[i]['object_id']}/scale{scenes[i]['scale_code']}/")
    memberships, boundary = selection(scores, scene_order)
    result_rows, verified = [], []
    categories = defaultdict(Counter)
    groups = defaultdict(list)
    for i, (scene, included) in enumerate(zip(scenes, memberships)):
        group_keys = ["all", scene["dataset"], "/".join(stratum(scene))]
        for k in group_keys:
            groups[k].append(i)
        with np.load(scene_file(output, i), allow_pickle=False) as data:
            reasons = json.loads(data["missing"].item())
            if "template_codes" in data:
                codes, labels = data["template_codes"], data["template_labels"]
            else:
                labels, codes = np.unique(data["template"], return_inverse=True)
            groups_for_templates = {"all_attempts": codes}
            groups_for_templates.update({name: codes[index] for name, index in zip(POOLS, included)})
            for name, members in groups_for_templates.items():
                tally = dict(zip(labels.tolist(), np.bincount(members, minlength=len(labels)).tolist()))
                for k in group_keys:
                    categories[k, name].update(tally)
            for k in group_keys:
                categories[k, "missing"].update(reasons)
            verified.append(dict(scene_id=scene["scene_id"], sha256=data["shard_sha"].item()))

        finite = scores[i][included[0]]
        n = len(finite)
        if sum(reasons.values()) + n != frozen["attempts_per_scene"]:
            raise ValueError(f"Attempts do not reconcile: {scene['scene_id']}")
        row = {k: scene[k] for k in ("dataset", "split", "commit", "object_id", "scale_code", "scene_id")}
        row.update(attempts=len(scores[i]), unscored=len(scores[i]) - n, S_zero=int(np.count_nonzero(finite == 0)))
        row.update({name: len(ids) for name, ids in zip(POOLS, included)})
        row.update({f"S_ge_{t}": int(np.count_nonzero(finite >= t)) for t in THRESHOLDS})
        row.update({f"S_q{q}": v for q, v in score_stats(finite).items()})
        result_rows.append(row)

    stats = {group: count_group(ids, frozen, result_rows, scores, memberships, categories, group)
             for group, ids in sorted(groups.items())}
    write(output / "statistics.json", dict(freeze_sha256=digest, global_boundary=boundary, groups=stats))
    write(output / "verified-shards.json", dict(freeze_sha256=digest, shards=verified))
    csv_rows(output / "by-object-and-scale.csv", result_rows)
    count_columns = ("attempts", "unscored", "S_zero", *POOLS, "S_ge_8", "S_ge_10", "S_ge_12")
    for field, name in (("object_id", "object"), ("scale_code", "scale")):
        aggregates = defaultdict(list)
        fields = ("dataset", "split", "commit", field)
        for i, row in enumerate(result_rows):
            aggregates[tuple(row[k] for k in fields)].append(i)
        aggregate_rows = []
        for k, ids in sorted(aggregates.items()):
            counts = {c: sum(result_rows[i][c] for i in ids) for c in count_columns}
            pooled = np.concatenate([scores[i][memberships[i][0]] for i in ids])
            row = dict(zip(fields, k), **counts, scenes=len(ids),
                       scored_rate=len(pooled) / counts["attempts"])
            row.update({f"S_q{q}": v for q, v in score_stats(pooled).items()})
            for name_ in (*POOLS, *(f"S_ge_{t}" for t in THRESHOLDS)):
                kept = [i for i in ids if result_rows[i][name_] > 0]
                row[f"{name_}_scenes"] = len(kept)
                row[f"{name_}_objects"] = len({scenes[i]["object_id"] for i in kept})
            aggregate_rows.append(row)
        csv_rows(output / f"by-{name}.csv", aggregate_rows)
    pending = output / "membership.pending"
    with pending.open("wb") as stream:
        np.savez(stream, freeze_sha=digest, selected=np.stack([
            np.stack([np.isin(np.arange(scores.shape[1]), ids) for ids in scene])
            for scene in memberships]))
    pending.replace(output / "membership.npz")
    print(f"Summarized {len(scenes)} scenes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    summarize(parser.parse_args().output)
