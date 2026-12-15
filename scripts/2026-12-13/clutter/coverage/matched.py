"""Matched physical layouts. Only horizontal positions of non-support neighbours may change at release."""

import json
import os
import time
import sys
import copy
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import numpy as np
import cover_layouts as base
from common import OUT, WORK, read, arrays, save
from inventory import X, official_test
from placement import propose, Reject
from scenes import read_scene, scene_file
from settle import settle, pose_drift

BINS = (
    "tray",
    "tray",
    "tray",
    "case",
    "case",
    "round",
    "rounded",
    "chamfer",
    "oval",
    "octagon",
    "scoop",
    "handles",
    "slotted",
    "rim",
    "deep",
    "flared",
    "bucket",
)


def init(name):
    global jobs, stands, sides, savepoint
    base.initialize()
    stands = [
        p
        for p in base.library[1]["base"]
        if p["top"] > 0.60 and 0.076 < p["d"][1] < 0.134 and 0.024 < p["d"][2] < 0.065
    ]
    sides = [
        p
        for p in base.library[1]["any"]
        if 0.066 < p["d"][2] < 0.14 and p["bottom"] > 0.21 and p["d"][1] > 0.036
    ]
    print("support bank", len(stands), "higher neighbours", len(sides), flush=True)
    assert stands and sides
    for p in read(OUT / "receipts/facets.json"):
        if "pose" in p and p["id"] < 57600:
            base.plan["options"].setdefault(p["uid"], []).insert(0, p["pose"])
    jobs = read(X / (name + "-targets.json"))
    restored = {
        p["uid"]: p["pose"]
        for p in read(OUT / "receipts/facets.json")
        if "pose" in p and p["id"] < 57600
    }
    for job in jobs:
        if job["oid"] in restored:
            job["original_pose"] = restored[job["oid"]]
    savepoint = name


def file(sid):
    return scene_file(sid) if savepoint == "match" else X / savepoint / f"{sid:06d}.npz"


def controlled(sid, source, pick, a, rng, job):
    # A broad stand creates finger clearance beneath slender objects. Planar fallback uses the same target.
    code = (sid - 60000) // 2 % 10
    mode = "single" if a < 12 else "scatter"
    if a < 4:
        if code in (0, 1) and max(pick["d"][:2]) < 0.12:
            mode = "fan"
        if code in (2, 3):
            mode = "chain"
        if code in (4, 5) and pick["d"][0] > 0.12 and pick["bottom"] > 0.25:
            mode = "bridge"
        if code == 6:
            mode = "ring"
        if code == 7:
            mode = "mixed"
    alt = mode in ["scatter", "ring", "mixed"]
    focus = 0 if alt else 1 if mode in ("single", "fan") else 2
    anchor = 1 if alt else 2 if mode == "single" else 3
    sp = 0.06 if a > 12 else float(rng.uniform(0.025, 0.23))
    tight = float(rng.uniform(0.87, 0.999))
    shape = str(rng.choice(BINS)) if a < 13 else "tray"
    n = int(rng.choice([4, 4, 5, 5, 6])) if a < 12 else 4
    if anchor == 3:
        n = max(n, 5)
    # The bridge algorithm samples the beam before its bases, then stores it as object 2.
    forced = {0 if mode == "bridge" else focus: pick}
    if mode in ("single", "chain"):
        forced[0] = stands[int(rng.integers(len(stands)))]
    if a < 20:
        forced[anchor] = sides[int(rng.integers(len(sides)))]
    x = propose(sid, a, mode, shape=shape, packing=sp, objects=n, library=base.library, forced=forced)
    assert all(base.roster[base.library[0][k]["oid"]]["role"] == "train" for k in x["assets"])
    x.update(
        targets=[focus],
        coverage=True,
        focus=job["oid"],
        focus_split="train",
        planned_form=mode,
        planned_bin=shape,
        fixed_instances=anchor,
        pair=(sid - 60000) // 2,
        source_scene=source,
        selection=job["reason"],
        intervention="move_neighbours",
    )
    assert base.library[0][x["assets"][focus]]["oid"] == job["oid"]
    if a >= 24 and "original_pose" in job:
        # Reuse a demonstrated planar rest orientation. A small positive clearance remains at release.
        x["release"][0][2] += 0.00004 - 0.003
        if a >= 100:
            reference = read_scene(source)
            i = reference["targets"][0]
            assert reference["assets"][i] == pick["i"]
            # Keep the measured stable inclination and the new horizontal position.
            if a % 2:
                x["release"][0][2:] = reference["release"][i][2:]
            else:
                x["release"][0][2:] = reference["settled"][i][2:]
                x["release"][0][2] += 0.00004 - reference["physics"]["min_z"][i]
    y = copy.deepcopy(x)
    x.update(twin=sid + 1, condition="sparse")
    y.update(id=sid + 1, twin=sid, condition="packed", p=round(tight, 5))
    for state in [x, y]:
        state["compact_goal_mm"] = round(0.35 + 80.0 * (1 - state["p"]) ** 2, 3)
        state["requested_gap_mm"] = state["compact_goal_mm"] if alt else None
    s0, t0 = settle(x, catalog=base.library[0])
    s1, t1 = settle(y, catalog=base.library[0])
    assert s0["bin"] == s1["bin"] and s0["assets"] == s1["assets"]
    a0, a1 = (np.array(s["release"]) for s in (s0, s1))
    assert np.array_equal(a0[:anchor], a1[:anchor]) and np.array_equal(a0[:, 2:], a1[:, 2:])
    q0, q1 = (np.array(s["settled"]) for s in (s0, s1))
    dr, tilt = pose_drift(q0[:anchor], q1[:anchor])
    if dr.max() > 0.003 or tilt.max() > 4:
        raise Reject("anchor moved")
    side0 = np.array(s0["physics"]["neighbor_mm"])[focus, anchor:]
    side1 = np.array(s1["physics"]["neighbor_mm"])[focus, anchor:]
    delta = float(side0.min() - side1.min())
    if delta < 25:
        raise Reject("insufficient gap contrast")
    if side1.min() > 36.0:
        raise Reject("neighbours too distant")
    if side0.min() < 38.0:
        raise Reject("loose side not clear")
    for x, gap in [(s0, side0), (s1, side1)]:
        x.update(
            pair_gap_mm=float(gap.min()),
            pair_delta_mm=round(delta, 3),
            pair_shift_mm=round(float(dr[focus]) * 1000, 5),
            pair_rotation_deg=round(float(tilt[focus]), 5),
        )
    return (s0, t0), (s1, t1)


def one(idx):
    sid = 60000 + idx * 2
    if all(file(s).is_file() for s in [sid, sid + 1]):
        return json.loads(np.load(file(sid))["meta"].item())
    job = jobs[idx]
    uid = job["oid"]
    src = job["source"]
    assert (
        base.roster[uid]["role"] == "train"
        and uid not in official_test
        and (src < 36000 or 36600 <= src < 57600)
    )
    rng = np.random.default_rng([4008, idx, source_number(src)])
    rejected = Counter()
    choices = base.plan["options"].get(uid, [])
    if not choices:
        return dict(error="missing support profile", uid=uid, idx=idx)
    # Prefer a second scale and a wide stable facet. Keep alternate modes for the final retries.
    prior = job["asset"]
    rank = sorted(choices, key=lambda p: (p["i"] == prior, -p["bottom"], abs(max(p["d"]) - 0.125)))
    for a in range(100 if os.environ.get("RETRY_FACET") else 0, 350 if "original_pose" in job else 65):
        pick = (
            rank[0]
            if a in [0, 1, 9]
            else rank[int(rng.integers(min(4, len(rank)) if a < 9 else len(rank)))]
        )
        if a >= 24 and "original_pose" in job:
            pick = job["original_pose"]
        try:
            pair = controlled(sid, src, pick, a, rng, job)
            for s, t in pair:
                s["rejected"] = dict(rejected) if s["condition"] == "sparse" else {}
                arrays(
                    file(s["id"]), meta=json.dumps(s, separators=(",", ":"), allow_nan=False), fall=t
                )
            return pair[0][0]
        except Reject as e:
            rejected[str(e)] += 1
    return dict(error="no accepted pair", uid=uid, idx=idx, rejected=dict(rejected))


def source_number(i):
    return int(i) + 100000


def main(name, start, end, cpus):
    init(name)
    if name != "match":
        (X / name).mkdir(exist_ok=True)
    else:
        for x in range(60, 60 + (len(jobs) * 2 + 999) // 1000):
            (WORK / "settled" / f"{x:03d}").mkdir(parents=True, exist_ok=True)
    assert end <= len(jobs)
    t0 = time.monotonic()
    errors = {}
    kinds = Counter()
    types = Counter()
    reasons = Counter()
    gap = []
    with ProcessPoolExecutor(cpus, mp_context=mp.get_context("fork")) as pool:
        fs = {pool.submit(one, k): k for k in range(start, end)}
        for j, f in enumerate(as_completed(fs), 1):
            r = f.result()
            reasons.update(r.get("rejected", {}))
            if "error" in r:
                errors[fs[f]] = r
            else:
                kinds.update([r["requested"]])
                types.update([r["bin"]["family"]])
                gap.append(r["pair_delta_mm"])
            if j % 100 == 0 or j == end - start or j == 10:
                summary = dict(
                    total=j,
                    accepted=sum(kinds.values()),
                    kinds=kinds,
                    bins=types,
                    rejection=reasons,
                    errors=errors,
                    delta_mm=np.percentile(gap, [0, 10, 50, 90, 100]).tolist() if gap else [],
                    elapsed=round(time.monotonic() - t0, 2),
                )
                print(j, len(errors), kinds, summary["delta_mm"], summary["elapsed"], flush=True)
                save(OUT / "receipts" / f"{name}-layouts-{start}.json", summary)


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
