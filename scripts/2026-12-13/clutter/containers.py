"""Open-top container library. The same solids drive contact, point sampling and browser drawing."""

import math

import numpy as np
from scipy.spatial import ConvexHull

NAMES = {
    "tray": "浅托盘",
    "case": "平口箱",
    "deep": "深箱",
    "long": "长条盒",
    "round": "圆筐",
    "octagon": "八角筐",
    "oval": "椭圆盆",
    "chamfer": "切角托盘",
    "flared": "外扩斜壁箱",
    "bucket": "锥形圆桶",
    "divider": "双格收纳盒",
    "cells": "四格托盘",
    "rim": "内沿箱",
    "handles": "提手周转箱",
    "scoop": "前低后高料箱",
    "slotted": "镂空篮",
    "rounded": "圆角收纳盒",
}
EXTRA = (
    "oval",
    "chamfer",
    "flared",
    "bucket",
    "divider",
    "rim",
    "handles",
    "scoop",
    "slotted",
    "rounded",
)


def family(b):
    if "family" in b:
        return b["family"]
    if b["sides"] == 8:
        return "octagon"
    if b["sides"] > 8:
        return "round"
    if max(b["width"], b["depth"]) / min(b["width"], b["depth"]) > 2.45:
        return "long"
    return "tray" if b["height"] <= 0.0501 else "deep" if b["height"] >= 0.15 else "case"


def variant(sid, mode):
    if sid < 6000:
        return None
    if mode == "grid" and (sid // 18) % 3 == 0:
        return "cells"
    if mode == "line" and (sid // 18) % 3 == 0:
        return "long"
    # Stable classes under retries; avoid a correlation between support role and container choice.
    return EXTRA[np.random.default_rng([1643, sid]).integers(len(EXTRA))]


def layout_bin(sid, mode, pieces, recipe, rng, kind=None):
    explicit = kind is not None
    kind = kind or variant(sid, mode)
    t = float(rng.choice([0.004, 0.006, 0.008, 0.010]))
    height = float(rng.uniform(0.036, 0.216))
    p = np.array([b["xyz"][:2] for b in pieces])
    e = np.array([b["size"][:2] for b in pieces]) / 2
    n = len(p)
    extra = {}
    if recipe == "natural":
        height = float(rng.uniform(0.15, 0.254))
    frozen = {"single": 2, "fan": 3, "chain": 3, "bridge": 3, "wedge": 3, "lean": 2}.get(mode, 1)
    if kind in ("divider", "cells"):
        axis = int(np.argmax(np.ptp(p, axis=0)))
        cuts = [axis] if kind == "divider" else [0, 1]
        for axis in cuts:
            if kind == "cells":
                cols = {4: 2, 6: 3, 8: 4, 9: 3, 12: 4}[n]
                a = (
                    np.arange(n) % cols < cols // 2
                    if axis == 0
                    else np.arange(n) // cols < (n // cols) // 2
                )
            else:
                c = p[:, axis].copy()
                c[:frozen] = c[:frozen].mean()
                a = c <= c[:frozen].mean()
                if a.all():
                    a[frozen:] = False
                if not a.any() or a.all() or not a[:frozen].all():
                    return None
            sep = t / 2 + rng.uniform(0.004, 0.025)
            p[a, axis] -= max(p[a, axis] + e[a, axis]) + sep
            p[~a, axis] -= min(p[~a, axis] - e[~a, axis]) - sep
        extra["divide_axes"] = cuts
        extra["divider_height"] = round(float(height * rng.uniform(0.58, 1.0)), 6)
    lo = (p - e).min(0)
    hi = (p + e).max(0)
    margin = rng.uniform(0.012, 0.055, 2)
    if kind == "long":
        margin[1] = rng.uniform(0.007, 0.023)
    if kind == "rim":
        margin = np.maximum(margin, 0.032)
    shift = -(hi + lo) / 2 + rng.uniform(-0.55, 0.55, 2) * margin
    dim = hi - lo + margin * 2
    if kind in ("cells", "divider"):
        extra["cut_at"] = shift.tolist()
    p += shift
    if kind in ("oval", "bucket"):
        scale = np.linalg.norm((abs(p) + e) / (dim * 0.5), axis=1).max()
        dim *= max(1.0, scale * 1.025)
        if kind == "bucket":
            dim[:] = dim.max()
        elif max(dim) / min(dim) < 1.20:
            dim[np.argmax(dim)] = min(dim) * 1.25
        if kind == "bucket":
            height = max(0.128, height)
        extra["flare"] = float(rng.uniform(0.065, 0.185)) if kind == "bucket" else 0.0
    elif kind == "flared":
        extra["flare"] = float(rng.uniform(0.07, 0.22))
        height = max(0.092, height)
    elif kind in ("chamfer", "rounded"):
        r = min(float(min(dim) * 0.18), float(margin.min() * (1.3 if kind == "chamfer" else 2.0)))
        extra["radius"] = round(r, 6)
        if kind == "chamfer":
            height = min(height, 0.068)
    elif kind == "handles":
        height = max(height, 0.108)
        extra["slot"] = min(0.121, dim[0] * 0.45)
    elif kind == "rim":
        height = max(height, 0.105)
        extra["lip"] = float(rng.uniform(0.008, 0.019))
    elif kind == "slotted":
        height = max(height, 0.121)
    elif kind == "scoop":
        height = max(height, 0.125)
        extra["front"] = float(
            rng.uniform(0.078, 0.116) if recipe == "natural" else rng.uniform(0.027, 0.061)
        )
        if recipe == "natural":
            dim += 0.062
            p[:, 1] += 0.016
    if dim.max() > (1.06 if mode == "line" else 0.86) or dim.min() < 0.084:
        return None
    for x, pt in zip(pieces, p):
        x["xyz"][:2] = pt
    if explicit:
        if kind == "tray":
            height = float(rng.uniform(0.021, 0.046))
        if kind == "case":
            height = float(rng.uniform(0.064, 0.13))
        if kind == "deep":
            height = float(rng.uniform(0.16, 0.245))
        if kind == "long":
            dim[0] = max(dim[0], 2.6 * dim[1])
            height = min(height, 0.115)
            if dim[0] > 1.12:
                return None
        if kind in ("round", "octagon"):
            dim[:] = 2 * np.linalg.norm(abs(p) + e, axis=1).max() + 0.008
    sides = {"oval": 24, "bucket": 20, "chamfer": 8, "rounded": 20, "round": 16, "octagon": 8}.get(
        kind, 4
    )
    return dict(
        family=kind,
        width=round(float(dim[0]), 6),
        depth=round(float(dim[1]), 6),
        height=round(height, 6),
        thickness=t,
        sides=sides,
        **extra,
    )


def outline(b):
    # Counterclockwise interior footprint. The first 6,000 use the original polygon apothems.
    x, y = b["width"] / 2, b["depth"] / 2
    k = family(b)
    if k == "rounded":
        a = []
        for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            r = b["radius"]
            t = (np.arange(5) / 4 + i) * np.pi / 2
            a.extend(zip(sx * (x - r) + r * np.cos(t), sy * (y - r) + r * np.sin(t)))
        return np.array(a)
    if k == "chamfer":
        r = b["radius"]
        return np.array(
            [
                [x, -y + r],
                [x, y - r],
                [x - r, y],
                [-x + r, y],
                [-x, y - r],
                [-x, -y + r],
                [-x + r, -y],
                [x - r, -y],
            ]
        )
    if k in ("oval", "bucket", "octagon", "round"):
        n = b["sides"]
        theta = (np.arange(n) + 0.5) * 2 * np.pi / n
        return np.stack([x * np.cos(theta), y * np.sin(theta)], 1) / np.cos(np.pi / n)
    return np.array([[-x, -y], [x, -y], [x, y], [-x, y]])


def solids(b):
    # A solid is a seven-value box [center, halfsize, yaw], or the vertices of one convex prism.
    x, y, h, t = b["width"] / 2, b["depth"] / 2, b["height"], b["thickness"]
    k = family(b)
    if k in ("oval", "bucket", "chamfer", "flared", "rounded"):
        xy = outline(b)
        factor = 1 + b.get("flare", 0)

        def layer(a, z):
            return np.column_stack([a, np.full(len(a), z)])

        outer = xy * (1 + t / min(x, y))
        yield np.vstack([layer(outer, -t), layer(outer, 0)])
        for i in range(len(xy)):
            j = (i + 1) % len(xy)
            quad = np.array([xy[i], xy[j], outer[j], outer[i]])
            yield np.vstack([layer(quad, 0), layer(quad * factor, h)])
        return
    yield [0.0, 0.0, -t / 2, x + t, y + t, t / 2, 0.0]
    n = b["sides"]
    if n > 4:
        for a in np.arange(n) * (2 * np.pi / n):
            yield [
                (x + t / 2) * np.cos(a),
                (x + t / 2) * np.sin(a),
                h / 2,
                t / 2,
                (x + t) * np.tan(np.pi / n),
                h / 2,
                float(a),
            ]
        return
    for sign in (-1, 1):
        if k == "scoop":
            # Sloping side panels meet the full-height back and lower front stop.
            left = sign * (x + t / 2)
            yield np.array(
                [
                    [xx, yy, zz]
                    for xx in (left - t / 2, left + t / 2)
                    for yy, zz in ((-y, 0), (y, 0), (y, h), (-y, b["front"]))
                ]
            )
        else:
            yield [sign * (x + t / 2), 0, h / 2, t / 2, y + t, h / 2, 0.0]
        if k == "handles":
            gap = b["slot"] / 2
            cap = 0.017
            opening = 0.036
            yield [
                0,
                sign * (y + t / 2),
                (h - cap - opening) / 2,
                x,
                t / 2,
                (h - cap - opening) / 2,
                0.0,
            ]
            for side in (-1, 1):
                yield [
                    side * (x + gap) / 2,
                    sign * (y + t / 2),
                    h - cap - opening / 2,
                    (x - gap) / 2,
                    t / 2,
                    opening / 2,
                    0.0,
                ]
            yield [0, sign * (y + t / 2), h - cap / 2, x, t / 2, cap / 2, 0.0]
        elif k == "slotted":
            base = h * 0.38
            cap = 0.022
            yield [0, sign * (y + t / 2), base / 2, x, t / 2, base / 2, 0.0]
            yield [0, sign * (y + t / 2), h - cap / 2, x, t / 2, cap / 2, 0.0]
            count = max(5, math.ceil(2 * x / 0.025))
            for px in np.linspace(-x + 0.007, x - 0.007, count):
                yield [
                    px,
                    sign * (y + t / 2),
                    (base + h - cap) / 2,
                    0.006,
                    t / 2,
                    (h - cap - base) / 2,
                    0.0,
                ]
        else:
            wh = b["front"] if k == "scoop" and sign < 0 else h
            yield [0, sign * (y + t / 2), wh / 2, x, t / 2, wh / 2, 0.0]
        if k == "rim":
            lip = b["lip"]
            yield [sign * (x - lip / 2), 0, h - t / 2, lip / 2, y, t / 2, 0.0]
            yield [0, sign * (y - lip / 2), h - t / 2, x - lip, lip / 2, t / 2, 0.0]
    for a in b.get("divide_axes", []):
        height = b["divider_height"]
        q = b["cut_at"][a]
        yield (
            [q, 0, height / 2, t / 2, y, height / 2, 0.0]
            if a == 0
            else [0, q, height / 2, x, t / 2, height / 2, 0.0]
        )


def triangles(part):
    if np.ndim(part) == 1:
        x, y, z, w, d, h, yaw = part
        c, s = np.cos(yaw), np.sin(yaw)
        B = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        vertices = np.array(
            [[a * w, b * d, k * h] for a in (-1, 1) for b in (-1, 1) for k in (-1, 1)]
        ) @ B.T + [x, y, z]
    else:
        vertices = np.asarray(part, float)
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    tri = vertices[faces]
    flip = (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * hull.equations[:, :3]).sum(1) < 0
    faces[flip] = faces[flip][:, ::-1]
    return vertices, faces
