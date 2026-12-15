"""Hold back a seeded sample of previously unexecuted screening rows for an independent false-reject audit."""

from pathlib import Path
import os, json, io, csv, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np, h5py
from common import save, read
from partitions import filename
import engine as e
from engine import W, V, J
from extract import table
from world import controllers, rotation
from playback import LABELS, STRESS

labels = [
    "skipped_by_floor_proxy",
    "bin",
    "neighbour",
    "early_target",
    "borderline_bin",
    "borderline_neighbour",
    "borderline_early_target",
]


def sample(start):
    tag = filename(start)
    rng = np.random.default_rng([5001102, start])
    found = defaultdict(list)
    with h5py.File(io.BytesIO((V / "rollouts" / (tag + ".h5")).read_bytes())) as f:
        for sid in range(start, start + 50):
            if sid not in e.keep:
                continue
            g = f[f"{sid:06d}"]
            s = g["screen"][:]
            used = g["screen_row"][:]
            ratio = s[:, :3] / np.array([0.002, 0.005, 0.003])
            peak = ratio.max(1)
            bad = np.where(s[:, 3] < 0, 0, 1 + ratio.argmax(1))
            bad[(peak <= 1.0000001) & (s[:, 3] == 9)] = -1
            bad[(bad > 0) & (peak <= 1.5)] += 3
            bad[used] = -1
            rand = rng.random(len(s))
            idx = np.flatnonzero((bad >= 0) & (rand < 0.025))
            if not len(idx):
                continue
            t = g["screen_target"][:]
            src = g["bank_source"][:]
            for i in idx:
                found[int(bad[i])].append((float(rand[i]), sid, int(t[i]), int(src[i]), int(i)))
    return {k: sorted(v)[:25] for k, v in found.items()}


def execute(t):
    sid, rows = t
    s = e.base(sid // 50)[0][sid]
    sim = e.simulator(s)
    result = []
    for category, j, src, idx in rows:
        ctrl, origin = (
            banks[0][s["assets"][j]] if src >= -96 else banks[1 if src >= -1192 else 2][sid, j]
        )
        i = np.flatnonzero(origin == src)
        assert len(i) == 1
        c = ctrl[i]
        q = sim.obj[j]
        w = controllers(c, q)
        points = e.keys(c)[0] @ rotation(q[3:]).as_matrix().T + q[:3]
        entry = max(0.08, max(sim.rim, s["physics"]["top"]) + 0.088 - points[0, :, 2].min())
        lift = max(0.115, sim.rim + 0.052 - s["physics"]["min_z"][j])
        status, metrics, axes, phase, trace = sim.execute(j, w[0], entry, lift)
        result.append(
            (
                sid,
                j,
                idx,
                src,
                labels[category],
                float(points[:, :, 2].min()),
                LABELS[status],
                int(status == 0 and (axes == STRESS).all()),
            )
        )
    return result


def main():
    global banks
    e.init()
    chunks = sorted({k // 50 * 50 for k in e.keep})
    temp = W / "countercheck.json"
    if not temp.exists():
        pool = defaultdict(list)
        with ProcessPoolExecutor(12, mp_context=get_context("fork")) as p:
            for d in p.map(sample, chunks, chunksize=2):
                for k, v in d.items():
                    pool[k] += v
        todo = defaultdict(list)
        for k in sorted(pool):
            data = sorted(pool[k])[:900]
            print(labels[k], len(data), flush=True)
            for _, sid, j, src, i in data:
                todo[sid].append((k, j, src, i))
        save(temp, list(todo.items()))
    todo = read(temp)
    banks = [table(key) for key in ("proposals", "directed", "refinements")]
    summary = {k: Counter() for k in labels}
    t = time.monotonic()
    with (
        (J / "reports/countercheck.csv").open("w", newline="") as output,
        ProcessPoolExecutor(18, mp_context=get_context("fork")) as p,
    ):
        w = csv.writer(output)
        w.writerow(
            [
                "scene",
                "slot",
                "screen_row",
                "source",
                "filter",
                "min_keypoint_z_m",
                "outcome",
                "strict",
            ]
        )
        for n, items in enumerate(p.map(execute, todo, chunksize=3), 1):
            for r in items:
                w.writerow(r)
                q = summary[r[4]]
                q["tested"] += 1
                q["strict"] += r[7]
                q[r[6]] += 1
            if n % 100 == 0 or n == len(todo):
                print(n, len(todo), round(time.monotonic() - t, 1), flush=True)
                save(J / "reports/countercheck.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
