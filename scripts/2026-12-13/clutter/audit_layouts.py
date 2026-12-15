"""Exhaustive pre-release validation of the scene catalogue and split isolation."""

import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from candidates import bank
from common import OUT, WORK, banned, save
from containers import NAMES, family, solids
from scenes import read_scene


def inspect(i):
    s, h = read_scene(i, True)
    n = s["n"]
    f = s["physics"]
    b = s["bin"]
    assert s["matched"] and s["id"] == i and 3 <= n <= 12 and len(s["assets"]) == n
    assert len(set(bank()[j]["sha"] for j in s["assets"])) == n
    assert h.shape[1:] == (n, 7) and np.isfinite(h).all()
    assert np.max(abs(np.linalg.norm(h[:, :, 3:], axis=2) - 1)) < 2e-5
    assert np.allclose(h[-1], s["settled"], atol=1e-6)
    birth = s.get("birth", [0] * n)
    assert len(birth) == n and sorted(birth) == birth and birth[0] == 0 and birth[-1] < len(h)
    assert np.allclose(h[birth, np.arange(n)], s["release"], atol=2e-6)
    assert abs((len(h) - 1) * 0.04 - s["settle_s"]) < 1.0e-4
    assert f["max_overlap"] <= 0.0025 and f["linear"] < 0.012 and f["angular"] < 0.24
    assert (
        f["drift"] < 0.0018
        and f["angle"] < 1.5
        and f["control_drift"] <= 0.003
        and f["control_angle"] <= 3
    )
    assert len(f["remove"]) == n and len(f["neighbor_mm"]) == n and len(f["wall_mm"]) == n
    links = {(a, b) for a, b, load in f["edges"] if load > 0.098}
    x = s["requested"]
    if x == "single":
        assert (1, 2) in links
    if x == "bridge":
        assert {(1, 3), (2, 3)} <= links
    if x == "fan":
        assert {(1, 2), (1, 3)} <= links
    if x == "chain":
        assert {(1, 2), (2, 3)} <= links
    if x == "lean":
        assert "lean" in f["motifs"] and 12 < f["inclination"] < 77
    if x == "wedge":
        assert "wedge" in f["motifs"] and {(1, 3), (2, 3)} <= links
    if x == "pile":
        assert f["off"]
    if s["recipe"] == "planar":
        assert all((0, j) in links for j in range(1, n + 1))
    assert family(b) in NAMES
    assert all(np.isfinite(np.array(p)).all() for p in solids(b))
    real = hashlib.sha256(
        json.dumps([s["bin"], s["assets"], s["settled"]], sort_keys=True).encode()
    ).hexdigest()
    d = (np.array(f["neighbor_mm"]) + 10000 * np.eye(n)).min(1)
    return (
        i,
        n,
        x,
        s["recipe"],
        s["assets"],
        family(b),
        s.get("release_mode", "simultaneous"),
        bool(f["off"]),
        len(f["off"]),
        real,
        f["max_overlap"],
        f["control_drift"],
        s["p"],
        d.tolist(),
        sum(max(y["shift_mm"]) >= 10 for y in f["remove"]),
        sum(s["rejected"].values()),
        len(h),
    )


def scan(start, end):
    labels = ["train", "test"]
    objects = [set(), set()]
    digests = [set(), set()]
    scales = [set(), set()]
    hist = [
        dict(
            structure=Counter(),
            family=Counter(),
            release_mode=Counter(),
            recipe=Counter(),
            size=Counter(),
            totals=Counter(),
        )
        for _ in labels
    ]
    hashes = set()
    max_pen = 0.0
    drift = 0.0
    dist = defaultdict(list)
    t0 = time.monotonic()
    all_ids, all_sha = banned()
    a = bank()
    with ProcessPoolExecutor(12) as pool:
        for pos, r in enumerate(pool.map(inspect, range(start, end), chunksize=32), 1):
            (
                i,
                n,
                x,
                rec,
                assets,
                fam,
                method,
                off,
                num,
                key,
                m,
                st,
                p,
                near,
                perturb,
                rejected,
                steps,
            ) = r
            assert key not in hashes
            hashes.add(key)
            k = int(i >= 36000)
            info = hist[k]
            max_pen = max(max_pen, m)
            drift = max(drift, st)
            if rec == "planar":
                dist[str(int(min(4, p * 5)))].extend(near)
            info["structure"][x] += 1
            info["recipe"][rec] += 1
            info["family"][fam] += 1
            info["size"][n] += 1
            info["release_mode"][method] += 1
            info["totals"].update(
                dict(
                    scenes=1,
                    objects=n,
                    with_elevated_object=int(off),
                    above_floor=num,
                    removal_gt_1cm=perturb,
                    rejected=rejected,
                    fall_frames=steps,
                )
            )
            for j in assets:
                item = a[j]
                objects[k].add(item["oid"])
                digests[k].add(item["sha"])
                scales[k].add(j)
                assert item["oid"] not in all_ids and item["sha"] not in all_sha
            if pos % 2000 == 0:
                print(pos, "sec", round(time.monotonic() - t0, 1), flush=True)
    for ids in (objects, digests, scales):
        assert ids[0].isdisjoint(ids[1])
    for j in range(2):
        hist[j]["totals"].update(
            unique_ids=len(objects[j]), mesh_count=len(digests[j]), asset_scale_pairs=len(scales[j])
        )
    result = dict(
        train=hist[0],
        test=hist[1],
        max_overlap_mm=max_pen * 1000,
        max_control_drift_mm=drift * 1000,
        gap_p10_p50_p90_mm={
            k: np.round(np.percentile(v, [10, 50, 90]), 3).tolist() for k, v in dist.items()
        },
        unique_layouts=len(hashes),
        split_id_overlap=0,
        split_sha_overlap=0,
        protected_overlap=0,
    )
    if start == 0 and end == 36600:
        assert len(hashes) == 36600
        save(OUT / "receipts/scene-audit.json", result)
        save(WORK / "used.json", [sorted(x) for x in scales])
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    scan(0, 36600)
