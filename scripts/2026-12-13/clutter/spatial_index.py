"""Join purely geometric diagnostics with the actual attempted target records, by absolute slot."""

import os
import csv
import json
import io
import sys
import time
import numpy as np
import h5py
import multiprocessing as mp
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from common import OUT, STAGE, read, save
from partitions import END, filename, part, targets
from spatial import CACHE, WEB, PITCH

ROLES = ("no_load_edge", "supports", "supported", "intermediate")
LEVELS = ("none", "one", "two_adjacent", "two_opposite", "three", "four")


def adjacency(m):
    n = int(m).bit_count()
    return 0 if n == 0 else 1 if n == 1 else 2 + (m in (3, 12)) if n == 2 else n + 1


def one(start):
    tag = filename(start)
    key = start // 50
    with np.load(io.BytesIO((CACHE / f"{key:04d}.npz").read_bytes())) as z:
        projected = z["projected"]
        gap = z["gap"]
        role = z["role"]
        counts = z["counts"]
    n = len(projected)
    assert n == counts.sum() and np.array_equal(projected.shape, [n, 13]) and gap.shape == (n, 4)
    rows = [json.loads(x) for x in (STAGE / "scenes" / (tag + ".jsonl")).read_text().splitlines()]
    j = np.concatenate([np.arange(a) for a in counts]).astype("i4")
    area = projected.sum(1)
    visible = projected[np.arange(n), j + 1]
    assert np.all(area > 0) and np.all(visible <= area) and np.all(visible >= 0)
    fraction = visible / area
    masks = np.stack(
        [np.sum((gap < k) * np.array([1, 2, 4, 8]), axis=1) for k in (5, 15, 30, 60)], axis=-1
    )
    shapes = np.array([adjacency(int(k)) for k in masks[:, 2]])
    bg = projected.copy()
    bg[np.arange(n), j + 1] = 0
    source = bg.argmax(1)
    source[bg.max(1) == 0] = -1
    active = np.zeros(n, bool)
    passes = np.zeros(n, "i4")
    attempts = np.zeros(n, "i4")
    wall = np.zeros(n, "f4")
    rem = np.zeros(n, "f4")
    ang = np.zeros(n, "f4")
    sid = []
    asset = []
    data = []
    first = 0
    off = np.zeros(n, bool)
    with h5py.File(io.BytesIO((STAGE / "rollouts" / (tag + ".h5")).read_bytes()), "r") as f:
        for s, m in zip(rows, counts, strict=True):
            k = s["id"]
            m = int(m)
            group = f[f"{k:06d}"]
            end = first + m
            assert s["n"] == m and s["observation_begin"] == first
            idx = group["target"][:]
            good = group["strict"][:]
            attempts[first:end] = np.bincount(idx, minlength=m)
            passes[first:end] = np.bincount(idx[good], minlength=m)
            active[first + np.array(targets(s), int)] = True
            wall[first:end] = s["physics"]["wall_mm"]
            rem[first:end] = [max(r["shift_mm"]) for r in s["physics"]["remove"]]
            ang[first:end] = [max(r["rotation_deg"]) for r in s["physics"]["remove"]]
            off[first + np.array(s["physics"]["off"], int) - 1] = True
            sid.extend([k] * m)
            asset.extend(s["assets"])
            view = []
            for r in range(first, end):
                assert active[r] == (attempts[r] > 0)
                # One compact browser record per slot. null = no eligible lateral neighbor in this direction.
                view.append(
                    [
                        int(visible[r]),
                        int(area[r]),
                        int(source[r]),
                        int(role[r]),
                        int(masks[r, 2]),
                        *[round(float(x), 2) if np.isfinite(x) else None for x in gap[r]],
                    ]
                )
            data.append(view)
            first = end
    assert first == n and (passes <= attempts).all()
    parts = dict(
        scene_id=np.array(sid, "i4"),
        instance=j.astype("u1"),
        asset_id=np.array(asset, "i4"),
        as_target=active,
        trials=attempts.astype("i2"),
        positives=passes.astype("i2"),
        projected_by_owner=projected,
        visible_fraction=fraction.astype("f4"),
        direction_gap_mm=gap,
        neighbor_sector_mask=masks.astype("u1"),
        pattern_at_30mm=shapes.astype("u1"),
        support_role=role,
        wall_mm=wall,
        above_floor=off,
        max_removal_mm=rem,
        max_removal_deg=ang,
    )
    groups = defaultdict(Counter)
    for name, array, values in [
        ("lateral_30mm", shapes, LEVELS),
        ("support_role", role, ROLES),
        (
            "top_visibility",
            np.digitize(fraction, [0.1, 0.25, 0.50, 0.75, 0.95]),
            ("0-10", "10-25", "25-50", "50-75", "75-95", "95-100"),
        ),
        (
            "wall_gap_mm",
            np.digitize(wall, [5, 15, 30, 60]),
            ("under5", "5-15", "15-30", "30-60", "60plus"),
        ),
        (
            "remove_mm",
            np.digitize(rem, [5, 10, 30, 80]),
            ("under5", "5-10", "10-30", "30-80", "80plus"),
        ),
    ]:
        for k, label in enumerate(values):
            subset = active & (array == k)
            groups[name + "|" + label].update(
                instances=int((array == k).sum()),
                targets=int(subset.sum()),
                positive_targets=int((passes[subset] > 0).sum()),
                trials=int(attempts[subset].sum()),
                strict=int(passes[subset].sum()),
            )
    return parts, groups, data


def build(end, workers):
    summaries = defaultdict(lambda: defaultdict(Counter))
    buf = defaultdict(list)
    browser = []
    t = time.monotonic()
    WEB.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        for j, (values, summary, data) in enumerate(ex.map(one, range(0, end, 50))):
            for k, v in values.items():
                buf[k].append(v)
            for k, v in summary.items():
                summaries[part(j * 50).split][k].update(v)
            browser += data
            if len(browser) == 200 or (j + 1) * 50 == end:
                save(WEB / f"{j // 4:04d}.json", browser)
                browser = []
            if (j + 1) % 100 == 0:
                print(j + 1, round(time.monotonic() - t, 2), flush=True)
    joined = {k: np.concatenate(v) for k, v in buf.items()}
    n = len(joined["scene_id"])
    offset = np.r_[np.int64(0), np.bincount(joined["scene_id"]).cumsum()].astype("i8")
    assert len(offset) == end + 1 and offset[-1] == n
    assert np.array_equal(joined["instance"], np.arange(n) - offset[joined["scene_id"]])
    for subset, results in summaries.items():
        for key in ("lateral_30mm", "wall_gap_mm", "support_role", "remove_mm", "top_visibility"):
            z = sum((v for k, v in results.items() if k.startswith(key + "|")), Counter())
            if end == END:
                r = read(STAGE / "manifest.json")[subset]
                assert z == Counter(
                    instances=r["instances"],
                    targets=r["targets"],
                    positive_targets=r["solved"],
                    trials=r["attempts"],
                    strict=r["positive"],
                )
    if end == END and os.environ.get("WRITE_REPORTS") == "1":
        out = STAGE / "reports"
        tmp = out / "spatial.tmp"
        with h5py.File(tmp, "w") as h:
            h.attrs.update(
                schema="clutter-spatial/v1",
                pitch_m=PITCH,
                projection="visual triangles, opaque bin, orthographic +Z looking down",
                directions=json.dumps(["+X", "-X", "+Y", "-Y"]),
                thresholds_mm=[5, 15, 30, 60],
                roles=json.dumps(ROLES),
                patterns=json.dumps(LEVELS),
                sentinel="unoccupied sector uses positive infinity",
                indices="instance zero-based, projected_by_owner column zero vessel and floor, columns 1..n are instances j+1",
            )
            h.create_dataset("offset", data=offset)
            for k, a in joined.items():
                h.create_dataset(k, data=a, shuffle=True, compression="lzf")
        tmp.replace(out / "spatial.h5")
        with (out / "spatial.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow("split dimension group instances targets solved_targets trials strict".split())
            for k, groups in summaries.items():
                for name, z in groups.items():
                    w.writerow(
                        [
                            k,
                            *name.split("|"),
                            z["instances"],
                            z["targets"],
                            z["positive_targets"],
                            z["trials"],
                            z["strict"],
                        ]
                    )
    res = dict(
        frames=end,
        instances=n,
        targets=int(joined["as_target"].sum()),
        trials=int(joined["trials"].sum()),
        total_positives=int(joined["positives"].sum()),
        partial=int((joined["visible_fraction"] < 0.95).sum()),
        below_half=int((joined["visible_fraction"] < 0.5).sum()),
        fully_hidden=int((joined["visible_fraction"] == 0).sum()),
        compound=int((joined["support_role"] == 3).sum()),
        changed_10mm=int((joined["max_removal_mm"] >= 10).sum()),
    )
    save(OUT / "receipts" / f"spatial-{end}.json", res)
    print(res, flush=True)


if __name__ == "__main__":
    build(*map(int, sys.argv[1:]))
