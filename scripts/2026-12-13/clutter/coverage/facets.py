"""Retry difficult shapes using hull-face normals with short releases. Physical gates stay unchanged."""

import json
import sys
import numpy as np
from scipy.spatial import ConvexHull
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import cover_layouts as base
from common import OUT, WORK, read, arrays, save
from inventory import X, official_test
from placement import propose, Reject
from scenes import scene_file, read_scene
from settle import settle
from world import Rotation
from profile_objects import alignment


def distinct_facets(uid):
    items = [(k, b) for k, b in enumerate(base.library[0]) if b["oid"] == uid]
    assert len(items) >= 1
    with np.load(WORK / "meshes" / (items[0][1]["sha"] + ".npz")) as z:
        pts = z["cv"].astype(float)
    hull = ConvexHull(pts)
    faces = pts[hull.simplices]
    sizes = np.linalg.norm(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1)
    ns = hull.equations[:, :3]
    normals = []
    for j in np.argsort(-sizes):
        if any(ns[j] @ p > 0.99999999 for p in normals):
            continue
        normals.append(ns[j])
        if len(normals) >= 72:
            break
    for r, norm in enumerate(normals):
        rt = alignment(norm)
        u = np.linalg.eigh(np.cov(rt.apply(pts)[:, :2].T))[1][:, -1]
        rt = Rotation.from_rotvec([0.0, 0.0, -np.arctan2(u[1], u[0])]) * rt
        for idx, item in sorted(items, key=lambda b: -int(b[1]["scale"])):
            x = rt.apply(pts) * (int(item["scale"]) / 100.0)
            lo = x.min(0)
            hi = x.max(0)
            yield dict(
                j=100 + r,
                rot=rt.as_quat(scalar_first=True).tolist(),
                i=idx,
                d=(hi - lo).tolist(),
                mid=((lo + hi) / 2).tolist(),
                top=0.0,
                bottom=0.0,
            )


def rescue(task):
    sid, uid, old = task
    assert base.roster[uid]["role"] == ("train" if sid < 57600 else "official")
    assert (uid in official_test) == (sid >= 57850)
    choices = list(distinct_facets(uid))
    rates = Counter()
    for a in range(len(choices) * 2):
        pick = choices[a % len(choices)]
        try:
            p = propose(
                sid,
                80 + a,
                "scatter",
                shape="tray",
                packing=0.22,
                library=base.library,
                objects=3,
                forced={0: pick},
            )
            h = 0.00004 if a < len(choices) else 0.00065
            p["release"][0][2] += h - 0.003
            p.update(
                targets=[0],
                coverage=True,
                focus=uid,
                focus_split=base.roster[uid]["role"],
                planned_form="scatter",
                planned_bin="tray",
                facet_release_m=h,
            )
            s, track = settle(p, catalog=base.library[0])
            s["rejected"] = dict(rates)
            arrays(
                X / "facets" / f"{sid}.npz",
                meta=json.dumps(s, separators=(",", ":"), allow_nan=False),
                fall=track,
            )
            print("pass", sid, a, pick["i"], uid, dict(rates), flush=True)
            return dict(id=sid, uid=uid, replaced=old, pose=pick, tries=a + 1)
        except Reject as e:
            rates[str(e)] += 1
    print("miss", sid, uid, dict(rates), flush=True)
    return dict(id=sid, uid=uid, error=dict(rates))


def run():
    base.initialize()
    (X / "facets").mkdir(exist_ok=True)
    tasks = [
        (int(k), v["focus"], None)
        for k, v in read(OUT / "receipts/x-layout-full.json")["errors"].items()
    ]
    for sid, uid in enumerate(read(OUT / "receipts/coverage-plan.json")["missing"], 57596):
        old = base.plan["ids"][sid - 36600]
        assert old in base.plan["ids"][: sid - 36600]
        tasks.append((sid, uid, old))
    with ProcessPoolExecutor(10) as pool:
        results = list(pool.map(rescue, tasks))
    save(OUT / "receipts/facets.json", results)


def commit():
    base.initialize()
    for q in read(OUT / "receipts/facets.json"):
        if "error" in q:
            continue
        sid = q["id"]
        dst = scene_file(sid)
        if dst.exists() and read_scene(sid).get("focus") == q["uid"]:
            continue
        if q["replaced"]:
            assert read_scene(sid)["focus"] == q["replaced"]
            assert not (WORK / "attempts" / f"{sid // 1000:03d}" / dst.name).exists()
            dst.rename(X / "facets" / f"{sid}.previous.npz")
        assert not dst.exists()
        (X / "facets" / f"{sid}.npz").rename(dst)
    print("Applied accepted facets")


if __name__ == "__main__":
    {"run": run, "commit": commit}[sys.argv[1]]()
