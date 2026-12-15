"""Deterministic procedural proposals. Requested structure is not a training label."""

import math
import os
from collections import defaultdict
from functools import lru_cache

import numpy as np
from common import WORK, read
from containers import layout_bin, variant
from layout_index import roles
from world import Rotation, rotation

PLANES = ("scatter", "grid", "line", "cluster", "ring", "mixed")
STACKS = ("single", "bridge", "fan", "chain", "lean", "wedge")
PLAN = sum(([p, STACKS[i], "pile"] for i, p in enumerate(PLANES)), [])


class Reject(Exception):
    pass


@lru_cache(maxsize=1)
def load():
    bank = read(WORK / "bank.json")
    options = read(
        WORK / ("validation.json" if os.environ.get("LAYOUT_SET") == "validation" else "layouts.json")
    )
    return role_groups(bank, options)


def role_groups(bank, options):
    groups = defaultdict(list)
    for x in options:
        for k in roles(x):
            groups[k].append(x)
        a, b, c = x["d"]
        if max(a, b, c) <= 0.200 and min(a, b, c) >= 0.014:
            groups["regular"].append(x)
    return bank, groups


def propose(sid, attempt, mode, *, library=None, shape=None, objects=None, packing=None, forced=None):
    if library is None and (sid >= 36000) != (os.environ.get("LAYOUT_SET") == "validation"):
        raise ValueError("Wrong asset split")
    bank, pool = library if library is not None else load()
    rng = np.random.default_rng([12132026, sid, attempt])
    forced = forced or {}
    chosen = {bank[row["i"]]["sha"] for row in forced.values()}
    if len(chosen) != len(forced):
        raise Reject("duplicate forced asset")
    slot = -1

    def pick(role, good=None, tries=65):
        nonlocal slot
        slot += 1
        if slot in forced:
            return forced[slot]
        arr = pool[role]
        for _ in range(tries):
            o = arr[rng.integers(len(arr))]
            sha = bank[o["i"]]["sha"]
            if sha not in chosen and (good is None or good(o)):
                chosen.add(sha)
                return o
        raise Reject("no compatible " + role)

    def put(obj, x, y, bottom=0.003, yaw=0.0, tilt=0.0, free=False):
        # Coordinates specify center of the yaw-aligned footprint, height at its lowest corner.
        Q = Rotation.random(random_state=rng) if free else Rotation.from_euler("ZY", [yaw, tilt])
        rot = Q * rotation(obj["rot"])
        size = abs(Q.as_matrix()) @ obj["d"]
        return dict(
            i=obj["i"],
            j=obj["j"],
            xyz=np.array([x, y, bottom + size[2] / 2]),
            quat=rot.as_quat(scalar_first=True),
            delta=Q.apply(obj["mid"]),
            size=size,
        )

    def floor_piece(o, angle):
        return put(o, 0, 0, yaw=angle)

    def shift(p, xy):
        p["xyz"][:2] = xy
        return p

    def pack_one(parts, p, anchor, angle, gap):
        # Slide in from a free direction. Stop at first expanded projected box.
        v = np.array([math.cos(angle), math.sin(angle)])
        a = parts[anchor]["xyz"][:2]
        t = 0.0
        v = np.where(abs(v) < 1.0e-8, 1.0e-8, v)
        for b in parts:
            span = (b["size"][:2] + p["size"][:2]) / 2 + gap
            low = (b["xyz"][:2] - a - span) / v
            high = (b["xyz"][:2] - a + span) / v
            start, end = np.minimum(low, high).max(), np.maximum(low, high).min()
            if start <= end:
                t = max(t, end)
        return shift(p, a + v * (t + 0.0005))

    p = float(rng.uniform())
    if mode in PLANES and sid >= 600 and sid // 18 % 3 == 0:
        p = float(rng.uniform(0.88, 1.0))
    if packing is not None:
        p = packing
    gap = 0.00035 + 0.08 * (1.0 - p) ** 2
    pieces = []
    recipe = "planar" if mode in PLANES else "natural" if mode == "pile" else "directed"
    count_rng = np.random.default_rng([781, sid])
    sizes = [4, 5, 6, 6, 7, 8, 9, 10, 12] if mode == "pile" else [3, 4, 5, 5, 6, 6, 7, 8]
    if mode == "grid":
        sizes = [4, 6, 6, 8, 9, 12]
    if mode == "line":
        sizes = [3, 4, 4, 5, 6]
    if mode == "ring":
        sizes = [4, 5, 6, 7, 8, 9]
    n = 6 if sid < 600 else int(count_rng.choice(sizes))
    if (shape or variant(sid, mode)) == "divider" and mode in ("bridge", "fan", "chain", "wedge"):
        n = max(n, 4)
    if objects is not None:
        n = objects
    if recipe == "planar":
        phase = rng.uniform(0, 2 * np.pi)
        for j in range(n):
            o = pick("any" if mode in ["grid", "line"] or j % 3 else "regular")
            angle = rng.choice([0, np.pi]) if mode in ["grid", "line"] else rng.uniform(-np.pi, np.pi)
            piece = floor_piece(o, angle)
            if j:
                anchor = 0
                if mode == "line":
                    bearing = 0.0
                    anchor = j - 1
                elif mode == "ring":
                    bearing = phase + j * 2 * np.pi / (n - 1) + rng.normal(0, 0.09)
                elif mode == "cluster":
                    bearing = phase + (j % 3) * 2.1
                    anchor = 0 if j <= max(1, n // 2) else n // 2
                elif mode == "mixed":
                    bearing = (
                        (0.0, np.pi / 2, np.pi, -np.pi / 2, phase, phase + 2, phase + 4)[j - 1]
                        if j <= 7
                        else phase + 2.4 * j
                    )
                else:
                    bearing = rng.uniform(-np.pi, np.pi)
                    anchor = int(rng.integers(j))
                pack_one(
                    pieces, piece, anchor, bearing, gap + (0.045 if mode == "cluster" and j == 3 else 0)
                )
            pieces.append(piece)
        if mode == "grid":
            ncol = {4: 2, 6: 3, 8: 4, 9: 3, 12: 4}[n]
            dims = np.array([b["size"][:2] for b in pieces]).reshape(n // ncol, ncol, 2)
            widths = dims[:, :, 0].max(0)
            heights = dims[:, :, 1].max(1)
            for j, b in enumerate(pieces):
                col = j % ncol
                row = j // ncol
                shift(
                    b,
                    [
                        widths[:col].sum() + gap * col + widths[col] / 2,
                        heights[:row].sum() + gap * row + heights[row] / 2,
                    ],
                )
    elif mode == "pile":
        # Nonintersecting initial vertical intervals; overlap is allowed in projection.
        falling = [pick("any") for _ in range(n)]
        pieces = [put(o, 0, 0, free=True) for o in falling]
        area = sum(x["size"][0] * x["size"][1] for x in pieces)
        width = max(
            max(x["size"][:2].max() for x in pieces) + 0.018, np.sqrt(area) * (0.64 + 0.30 * (1 - p))
        )
        width = min(width, 0.48)
        span_fraction = rng.uniform(0.26, 0.97)
        high = bool(rng.integers(2))
        drop_offset = rng.uniform(0.18, 0.4) if high else 0.0
        for j, b in enumerate(pieces):
            span = (width - b["size"][:2]) * (0.5 * span_fraction)
            if min(span) < 0:
                raise Reject("small bin")
            shift(b, rng.uniform(-span, span))
            prev = [
                other["xyz"][2] + other["size"][2] / 2
                for other in pieces[:j]
                if np.all(
                    abs(other["xyz"][:2] - b["xyz"][:2])
                    < (b["size"][:2] + other["size"][:2]) / 2 + 0.008
                )
            ]
            b["xyz"][2] = max(prev, default=drop_offset) + b["size"][2] / 2 + rng.uniform(0.006, 0.026)
    else:
        if mode in ("single", "fan", "chain"):
            o = pick("wide" if mode == "fan" else "base")
            L, W, H = o["d"]
            pieces = [put(o, 0, 0)]
            if mode == "fan":
                for sign in [-1, 1]:
                    u = pick("small", lambda s: s["d"][0] < L * 0.47 and s["d"][1] < W * 0.85)
                    pieces.append(put(u, sign * L * 0.245, 0, H + 0.014, yaw=rng.uniform(-0.15, 0.15)))
            else:
                u = pick(
                    "pad" if mode == "chain" else "small",
                    lambda s: s["d"][0] < L * 0.94 and s["d"][1] < W * 0.96,
                )
                dx, dy = (
                    rng.uniform(-0.22, 0.22, 2) * np.array([L, W]) * (0.3 if mode == "chain" else 1)
                )
                pieces.append(put(u, dx, dy, H + 0.012, yaw=rng.uniform(-0.45, 0.45)))
                if mode == "chain":
                    a, b, c = u["d"]
                    v = pick("small", lambda s: s["d"][0] < a * 1.2 and s["d"][1] < b * 1.2)
                    pieces.append(put(v, dx, dy, H + c + 0.024, yaw=rng.uniform(-0.25, 0.25)))
        elif mode in ("bridge", "wedge"):
            top = pick("beam" if mode == "bridge" else "round")
            a, b, c = top["d"]
            inside = a * rng.uniform(0.37, 0.54) if mode == "bridge" else b * rng.uniform(0.48, 0.76)
            left = pick("pad", lambda x: x["d"][2] > 0.05 and x["d"][1] < 0.084)
            h = left["d"][2]
            right = pick("pad", lambda x: abs(x["d"][2] - h) < 0.003 and x["d"][1] < 0.084, 280)
            for sign, u in [(-1, left), (1, right)]:
                pieces.append(put(u, sign * (inside + u["d"][1]) / 2, 0, yaw=np.pi / 2))
            yaw = (np.pi / 2 if mode == "wedge" else 0) + rng.uniform(-0.18, 0.18)
            pieces.append(
                put(top, rng.uniform(-0.006, 0.006), 0, max(h, right["d"][2]) + 0.019, yaw=yaw)
            )
        elif mode == "lean":
            rod = pick("rod", lambda x: x["d"][0] > 0.14)
            a, b, c = rod["d"]
            base = pick("block", lambda x: 0.30 * a < x["d"][2] < 0.61 * a and x["d"][0] > 0.075)
            ang = math.asin((base["d"][2] + 0.008) / (0.71 * a))
            edge = 0.71 * a * math.cos(ang)
            pieces = [
                put(base, edge + base["d"][1] / 2, 0, yaw=np.pi / 2),
                put(rod, 0.5 * (a * math.cos(ang) - c * math.sin(ang)), 0, 0.006, tilt=-ang),
            ]
        else:
            raise ValueError(mode)
        while len(pieces) < n:
            k = len(pieces)
            extra = floor_piece(pick("any"), rng.uniform(0, 2 * np.pi))
            pieces.append(pack_one(pieces, extra, 0, k * 2.38 + rng.uniform(-0.3, 0.3), gap + 0.014))

    if recipe == "directed":
        phi = rng.uniform(-np.pi, np.pi)
        turn = Rotation.from_rotvec([0, 0, phi])
        for b in pieces:
            b["xyz"] = turn.apply(b["xyz"])
            b["quat"] = (turn * rotation(b["quat"])).as_quat(scalar_first=True)
            b["delta"] = turn.apply(b["delta"])
            b["size"] = abs(turn.as_matrix()) @ b["size"]
    xy = np.array([o["xyz"][:2] for o in pieces])
    half = np.array([o["size"][:2] for o in pieces]) / 2
    lo = (xy - half).min(0)
    hi = (xy + half).max(0)
    # The wall condition is sampled separately from the inter-object gap.
    if mode == "pile":
        offset = np.zeros(2)
        dim = np.array([width, width])
        sides = int(rng.choice([4, 4, 4, 8, 16]))
        if sides != 4:
            rad = np.linalg.norm(abs(xy) + half, axis=1).max()
            dim = np.maximum(dim, 2 * rad + 0.012)
    else:
        offset = -(lo + hi) * 0.5
        margin = rng.uniform(0.015, 0.077, size=2)
        sides = 4 if mode == "line" else int(rng.choice([4, 4, 4, 4, 8, 16]))
        if sides == 4:
            dim = hi - lo + margin * 2
            offset += margin * rng.uniform(-0.87, 0.87, 2)
        else:
            radius = np.linalg.norm(np.abs(xy + offset) + half, axis=1).max() + margin[0]
            dim = np.array([radius, radius]) * 2
        if dim.max() > 0.96 or (mode != "line" and dim.max() > 0.78):
            raise Reject("oversize")
    h = (
        float(rng.choice([0.025, 0.05, 0.085, 0.125, 0.175, 0.22]))
        if mode != "pile"
        else float(rng.choice([0.135, 0.18, 0.235, 0.26]))
    )
    bin = dict(
        width=round(float(dim[0]), 6),
        depth=round(float(dim[1]), 6),
        height=h,
        thickness=0.006,
        sides=sides,
    )
    if shape or sid >= 6000:
        extra = layout_bin(sid, mode, pieces, recipe, rng, kind=shape)
        if extra is None:
            raise Reject("container fit")
        bin = extra
        offset = np.zeros(2)
    release = []
    for b in pieces:
        b["xyz"][:2] += offset
        release.append(np.r_[b["xyz"] - b["delta"], b["quat"]].tolist())
    return dict(
        id=int(sid),
        attempt=int(attempt),
        recipe=recipe,
        requested=mode,
        n=n,
        p=round(p, 5),
        drop_offset=round(float(drop_offset), 5) if mode == "pile" else None,
        drop_span=round(float(span_fraction), 5) if mode == "pile" else None,
        requested_gap_mm=round(1000 * gap, 3) if recipe == "planar" else None,
        bin=bin,
        assets=[b["i"] for b in pieces],
        proposed_pose=[b["j"] for b in pieces],
        release=release,
    )
