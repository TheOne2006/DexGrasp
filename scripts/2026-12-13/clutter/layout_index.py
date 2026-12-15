"""Cache oriented footprints and near-horizontal contact patches for support-aware placement."""

import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from common import OUT, WORK, read, save
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


@lru_cache(8)
def poses(origin):
    with np.load(WORK / "bank" / Path(origin).with_suffix(".npz")) as b:
        return b["world"]


def patch(p, size):
    if len(p) < 3:
        return 0.0
    try:
        return min(1.0, ConvexHull(p[:, :2]).volume / (size[0] * size[1]))
    except QhullError:
        return 0.0


def analyze(group):
    ref = group[0][1]
    with np.load(WORK / "meshes" / (ref["sha"] + ".npz")) as pack:
        cv = pack["cv"].astype(float)
    # A few point pairs suffice for yaw proposals; use complete collision vertices for the final footprint.
    sub = cv[:: max(1, len(cv) // 128)]
    theta = np.arange(12) * (np.pi / 24)
    A = np.stack([np.cos(theta), -np.sin(theta)], 0)
    B = np.stack([np.sin(theta), np.cos(theta)], 0)
    res = []
    for k, item in group:
        scale = int(item["scale"]) / 100
        options = []
        for j, p in enumerate(poses(item["origin"])[item["p0"] : item["p0"] + item["pn"]]):
            R = Rotation.from_quat(p[3:], scalar_first=True)
            v = R.apply(sub)[:, :2]
            angle = theta[(np.ptp(v @ A, axis=0) * np.ptp(v @ B, axis=0)).argmin()]
            rf = Rotation.from_rotvec([0, 0, angle]) * R
            x = rf.apply(cv) * scale
            if np.ptp(x[:, 0]) < np.ptp(x[:, 1]):
                rf = Rotation.from_rotvec([0, 0, np.pi / 2]) * rf
                x = rf.apply(cv) * scale
            lo = x.min(0)
            hi = x.max(0)
            d = hi - lo
            if d.min() < 0.007 or d.max() > 0.355 or abs(lo[2] + p[2]) > 0.015:
                continue
            top = patch(x[x[:, 2] > hi[2] - 0.002], d)
            bottom = patch(x[x[:, 2] < lo[2] + 0.002], d)
            options.append(
                dict(
                    i=k,
                    j=j,
                    rot=rf.as_quat(scalar_first=True).tolist(),
                    d=d.round(6).tolist(),
                    mid=((hi + lo) * 0.5).round(7).tolist(),
                    top=round(top, 4),
                    bottom=round(bottom, 4),
                )
            )
        res.extend(options)
    return res


def roles(x):
    a, b, c = x["d"]
    t = x["top"]
    u = x["bottom"]
    if 0.038 < a < 0.165 and 0.018 < b < 0.135 and 0.012 < c < 0.178:
        yield "any"
    if 0.035 < a < 0.087 and 0.02 < b < 0.075 and 0.013 < c < 0.09 and u > 0.16:
        yield "small"
    if 0.085 < a < 0.21 and b > 0.068 and 0.018 < c < 0.104 and t > 0.45 and u > 0.26:
        yield "base"
    if 0.135 < a < 0.25 and b > 0.075 and 0.025 < c < 0.092 and t > 0.49 and u > 0.30:
        yield "wide"
    if 0.047 < a < 0.122 and 0.04 < b < 0.095 and 0.032 < c < 0.125 and t > 0.36 and u > 0.25:
        yield "pad"
    if 0.123 < a < 0.295 and 0.022 < b < 0.09 and 0.01 < c < 0.065 and a / b > 1.85 and u > 0.35:
        yield "beam"
    if 0.122 < a < 0.265 and b < 0.085 and c < 0.072 and a / max(b, c) > 1.92:
        yield "rod"
    if 0.06 < a < 0.129 and 0.045 < b < 0.112 and 0.026 < c < 0.135 and u > 0.24:
        yield "block"
    if (
        0.046 < a < 0.10
        and 0.040 < b < 0.097
        and 0.038 < c < 0.098
        and max(a, b, c) < 1.55 * min(a, b, c)
        and t < 0.25
    ):
        yield "round"


def main():
    bank = read(WORK / "bank.json")
    mesh = {a["sha"]: a for a in read(WORK / "meshes.json")}
    groups = defaultdict(list)
    validation = os.environ.get("LAYOUT_SET") == "validation"
    label = "validation" if validation else "layouts"
    limits = Counter()
    for i, o in enumerate(bank):
        m = mesh.get(o["sha"])
        if not m or not (25 <= m["n"] <= 44 if validation else 1 <= m["n"] <= 24):
            limits["missing_or_outside_piece_interval"] += 1
            continue
        groups[o["sha"]].append((i, o))
    start = time.monotonic()
    opts = []
    with ProcessPoolExecutor(16) as ex:
        for i, rows in enumerate(ex.map(analyze, groups.values(), chunksize=8)):
            opts.extend(rows)
            if i % 500 == 0:
                print(i, len(opts), round(time.monotonic() - start, 2), flush=True)
    summary = dict(
        roles=Counter(v for o in opts for v in roles(o)),
        combinations=len(set(x["i"] for x in opts)),
        total=len(opts),
        objects=len(set(bank[x["i"]]["oid"] for x in opts)),
        exclusions=limits,
    )
    print(summary)
    save(WORK / (label + ".json"), opts)
    save(OUT / "receipts" / (label + ".json"), summary)


if __name__ == "__main__":
    main()
