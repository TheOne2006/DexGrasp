"""Rerank new FM proposals and soft screening failures. All labels use the original dynamics."""

from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time, json, os
import numpy as np
import engine as e
from engine import W, V, J
from common import read
from playback import require_control
from candidates import screen
from world import rotation, controllers


def load(idx):
    d = e.load(W / f"bank-{wave}" / f"{idx:05d}.npz")
    assert d["fingerprint"].item() == fingerprint and int(d["offset"]) == idx * 32
    assert d["ptr"][0] == 0 and np.all(np.diff(d["ptr"]) >= 0)
    assert len(d["ptr"]) == min(32, len(e.order) - 32 * idx) + 1
    assert len(d["ctrl"]) == len(d["number"]) == len(d["error"]) == d["ptr"][-1]
    assert np.all((d["number"] >= 0) & (d["number"] < 512)) and np.all(d["error"] <= 0.003)
    return d


def prepare(phase):
    global wave, fingerprint, packed, limits, phase_name
    phase_name = phase
    wave = int(phase.removeprefix("wave"))
    conf = read(W / (phase + ".json"))
    fingerprint = conf["fingerprint"]
    limits = conf["limits"]
    packed = []
    with ThreadPoolExecutor(8) as pool:
        for d in pool.map(load, range(conf["blocks"])):
            packed.append(d)
    if wave == 0 and conf.get("assist"):
        setup_assist()
    print(
        "loaded",
        phase,
        len(packed),
        "blocks",
        sum(len(q["number"]) for q in packed),
        "controls",
        flush=True,
    )


aid = {}


def setup_assist():
    for name in ("assist-extra0", "assist-extra1"):
        p = J / "aux/guard/runs" / name / "result.json"
        while not p.exists():
            if (J / "aux/extras-disabled.json").exists():
                break
            time.sleep(30)
        if p.exists():
            assert read(p)["status"] == "PASS"
    absorb("train", "aid")
    if not (J / "aux/extras-disabled.json").exists():
        absorb("extra", "aid-extra")


def absorb(split, folder):
    slots = read(W / f"aid-{split}.json")
    expected = read(J / "aux/decision.json")["trained"]
    assert read(J / "aux/decision.json")["enable"]
    for start in range(0, len(slots), 128):
        p = e.load(W / folder / f"clutter-{start:05d}.npz")
        assert p["model"].item() == expected and int(p["step"]) == start
        for r, (sid, j, key) in enumerate(slots[start : start + 128]):
            assert sid in e.keep and (sid, j) not in aid
            a, b = p["offset"][r : r + 2]
            if b > a:
                aid[sid, j] = (
                    key,
                    p["ctrl"][a:b],
                    p["error"][a:b],
                    -2000000 - p["source"][a:b].astype("i4"),
                )
    print("scene-conditioned targets with eligible IK", len(aid), flush=True)


def order_tasks(tasks):
    order = np.random.default_rng(916511 + wave).permutation(len(tasks))
    return [tasks[idx] for idx in order]


@lru_cache(168)
def proposals(key):
    pos = e.order[key]
    b = pos // 32
    i = pos % 32
    if b >= len(packed):
        return None
    d = packed[b]
    a, z = d["ptr"][i : i + 2]
    if a == z:
        return None
    ctrl = d["ctrl"][a:z]
    return (
        ctrl,
        e.keys(ctrl).astype("f4"),
        d["error"][a:z],
        -1000000 - 512 * wave - d["number"][a:z].astype("i4"),
    )


@lru_cache(4)
def border(index):
    return e.load(W / "border" / f"{index:04d}.npz")


def pool_for(sid, j, k, row):
    data = proposals(k)
    if wave != 0:
        return data
    if (sid, j) in aid:
        uid, c, err, index = aid[sid, j]
        assert e.catalog[k]["oid"] == uid
        extra = (c, e.keys(c).astype("f4"), err, index)
        data = extra if data is None else tuple(np.concatenate(v) for v in zip(extra, data))
    x = border(sid // 50)
    assert tuple(x["slot"][row]) == (sid, j, k)
    a, b = x["start"][row : row + 2]
    if a == b:
        return data
    c = x["ctrl"][a:b]
    old = (c, e.keys(c).astype("f4"), np.zeros(len(c), "f4"), x["source"][a:b])
    if data is None:
        return old
    return tuple(np.concatenate(v) for v in zip(old, data))


def schedule(sim, j, data, allow):
    c, k, err, src = data
    world, entry, lift, raw, valid = screen(sim, j, data)
    # Do not equate a failed kinematic pose with physical failure. Examine borderline
    # penetration, then a short list whose hand landmarks barely intersect the floor.
    missing = raw[:, 3] != raw[:, 3]
    if missing.any():
        z = rotation(sim.obj[j, 3:]).as_matrix()[2]
        clearance = (k @ z).min((1, 2)) + sim.obj[j, 2]
        trial = np.flatnonzero(missing & (clearance >= -0.014))
        extra = trial[np.argsort(-clearance[trial], kind="stable")[:10]]
        if len(extra):
            raw[extra] = sim.screen(j, world[extra], entry[extra])
    penalty = np.nan_to_num(raw[:, :3], nan=1.0) / [0.002, 0.005, 0.003]
    ratio = penalty.max(1)
    ratio[raw[:, 3] != 9] += 1
    axis = rotation(world[:, 1, 3:7]).as_matrix()[:, :, 2]
    cost = ratio + 0.11 * penalty.sum(1) + 0.18 * axis[:, 2] + err * 40.0
    # Previously unused near-boundary candidates get a reserved opportunity.
    cost[src > -1000000] -= 2.5
    cost[src <= -2000000] -= 1.25
    order = np.argsort(cost, kind="stable")
    hard = order[ratio[order] <= 1.5]
    limit = max(0, allow - len(hard))
    marginal = order[(ratio[order] > 1.5) & (ratio[order] <= 3.5)]
    soft = marginal[: min(limit, 8)]
    if len(hard) + len(soft) < 4:
        soft = order[ratio[order] > 1.5][: 4 - len(hard)]
    return world, entry, lift, np.concatenate((hard, soft)), int(valid.sum()), len(hard)


def prior(start):
    out = {}
    for phase in ["reuse"] + [f"wave{k}" for k in range(wave)]:
        v = e.load(W / phase / f"{start:06d}.npz")
        require_control(v)
        slots = v["slot"][v["strict"]]
        scenes = v["scene"][v["strict"]]
        for sid, j, c in zip(scenes, slots, v["ctrl"]):
            out.setdefault((int(sid), int(j)), []).append(c[1])
    return out


def process(start, out):
    scenes, src, shifts = e.base(start // 50)
    acc = e.Record()
    hist = prior(start)
    for sid in range(start, start + 10):
        if sid not in e.keep:
            continue
        s = scenes[sid]
        assert s["split"] == "train"
        sim = None
        acc.counts.update(scenes=1, instances=s["n"])
        for j, k in enumerate(s["assets"]):
            row = shifts[sid] + j
            assert k in e.order and tuple(src["slot"][row]) == (sid, j, k)
            before, ok = e.previous(src, row)
            pre = hist.get((sid, j), ())
            goal = limits["per_target"] - ok - len(pre)
            if goal <= 0:
                continue
            data = pool_for(sid, j, k, row)
            if data is None:
                continue
            if sim is None:
                sim = e.simulator(s)
            if pre:
                before = np.concatenate([before, controllers(np.stack(pre), sim.obj[j])])
            w, entry, lift, seq, valid, margin = schedule(sim, j, data, limits["attempts"])
            acc.counts.update(available=len(w), geometric=valid, within_margin=margin)
            acc.attempt(
                sim, j, data[0], w, entry, lift, seq, data[3], before, goal, limits["attempts"]
            )
    acc.counts["aid_tried"] = sum(int(row[2] <= -2000000) for row in acc.rows)
    acc.counts["aid_positive"] = sum(int(row[2] <= -2000000 and row[8]) for row in acc.rows)
    acc.counts["border_positive"] = sum(int(row[2] > -1000000 and row[8]) for row in acc.rows)
    return acc.finish(out)
