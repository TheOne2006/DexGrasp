"""Internal physical comparison; no official test rows or reference pose conditions."""

import sys, io, os, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from multiprocessing import get_context
from functools import lru_cache
import engine as e
from engine import W, V, J, simulator
from common import read, save
from partitions import filename
from candidates import screen
from playback import LABELS, mode, require_control

O = J / "aux"
labels = ("floating", "unadapted", "clutter")


@lru_cache(None)
def scenes(tag):
    return list(map(json.loads, (V / "scenes" / (tag + ".jsonl")).read_text().splitlines()))


def one(i):
    dest = O / "benchmark" / f"trial-{i:04d}.json"
    if dest.exists():
        existing = read(dest)
        require_control(existing)
        return {name: existing[name] for name in labels}
    sid, j, k = jobs[i]
    s = scenes(filename(sid))[sid % 50]
    assert s["split"] == "internal" and s["id"] == sid
    assert e.catalog[s["assets"][j]]["oid"] == k and k not in training_ids
    sim = simulator(s)
    output = {}
    for name in labels:
        a, r = divmod(i, 48)
        sample = packs[a][name]
        l, u = sample["offset"][r : r + 2]
        ctrl = sample["ctrl"][l:u]
        result = [-1] * 12
        passed = [False] * 12
        if len(ctrl):
            world, entry, lift, st, mask = screen(
                sim, j, (ctrl, e.keys(ctrl), sample["error"][l:u], sample["source"][l:u])
            )
            for idx, t in enumerate(sample["source"][l:u]):
                code, metrics, axes, ph, tr = sim.execute(j, world[idx], float(entry[idx]), lift)
                result[int(t)] = int(code)
                passed[int(t)] = bool(code == 0 and (axes == 500).all())
        output[name] = dict(status=result, passed=passed)
    save(dest, dict(output, grasp_control=mode(), native_sha256=sim.lib.fingerprint))
    return output


if __name__ == "__main__":
    jobs = read(W / "aid-internal.json")
    report = read(O / "comparison-gpu.json")
    assert len(jobs) == 384 and report["split"] == "internal"
    e.catalog = {int(k): v for k, v in read(V / "assets/catalog.json").items()}
    e.hand = e.URDFHand(V / "hand/hand_spec.json")
    e.frame = np.asarray(e.hand.spec["official_from_grasp_rotation"])
    training_ids = {v["oid"] for v in read(W / "bank.json")}
    packs = []
    for a in range(0, len(jobs), 48):
        chunk = {name: e.load(O / "benchmark" / f"{name}-{a:05d}.npz") for name in labels}
        assert len({z["noise"].item() for z in chunk.values()}) == 1
        assert all(
            z["model"].item() == report["models"][name]["checkpoint"] for name, z in chunk.items()
        )
        packs.append(chunk)
    scores = {k: Counter() for k in labels}
    paired = Counter()
    with ProcessPoolExecutor(int(sys.argv[1]), mp_context=get_context("fork")) as ex:
        fs = [ex.submit(one, i) for i in range(len(jobs))]
        for count, f in enumerate(as_completed(fs), 1):
            res = f.result()
            for name, r in res.items():
                scores[name].update(
                    total=12,
                    ik=12 - r["status"].count(-1),
                    extracted=r["status"].count(0),
                    positive=sum(r["passed"]),
                    solved=int(any(r["passed"])),
                )
            a, b = [any(res[k]["passed"]) for k in ("floating", "clutter")]
            paired[
                "both" if a and b else "only_clutter" if b else "only_floating" if a else "neither"
            ] += 1
            if count % 32 == 0:
                print(count, scores, paired, flush=True)
    for key, h in scores.items():
        assert h["ik"] == report["models"][key]["eligible"]
        h.update(
            rate_raw=h["positive"] / h["total"],
            rate_ik=h["positive"] / max(1, h["ik"]),
            rate_object=h["solved"] / len(jobs),
        )
    a, b = scores["floating"], scores["clutter"]
    # The adapted stream supplements (never replaces) the existing generator. Require gain in at least
    # one primary metric and no material regression in the other, or substantial complementary coverage.
    better = (b["solved"] >= a["solved"] and b["positive"] > a["positive"]) or (
        b["solved"] > a["solved"] and b["positive"] >= 0.95 * a["positive"]
    )
    diversity = (
        paired["only_clutter"] >= round(0.05 * len(jobs))
        and b["positive"] >= 0.90 * a["positive"]
        and b["solved"] >= 0.95 * a["solved"]
    )
    result = dict(
        grasp_control=mode(),
        scores=scores,
        cross=paired,
        internal_targets=len(jobs),
        enable=bool(better or diversity),
        improved=bool(better),
        complementary=bool(diversity),
        trained=report["models"]["clutter"]["checkpoint"],
    )
    save(O / "decision.json", result)
    print(result)
