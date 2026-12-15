"""Coverage phase: lock one foreground identity before any placement. Every other instance is context."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import multiprocessing as mp
import sys
import time
import numpy as np
from common import WORK, OUT, arrays, read, save
from inventory import X, V, official_test
from placement import Reject, propose, role_groups
from scenes import scene_file, read_scene
from containers import NAMES
from settle import settle


def initialize():
    global library, plan, roster
    plan = json.load(gzip.open(X / "goals.json.gz"))
    bank = read(X / "allbank.json")
    prior = read(V / "assets/catalog.json")
    shapes = read(WORK / "meshes.json")
    easy = {z["sha"] for z in shapes if z["n"] <= 8}
    background = [
        p for p in json.load(gzip.open(V / "assets/placements.json.gz")) if bank[p["i"]]["sha"] in easy
    ]
    assert all(
        prior[str(p["i"])]["split"] == "train" and bank[p["i"]]["oid"] not in official_test
        for p in background
    )
    library = role_groups(bank, background)
    roster = {o["oid"]: o for o in read(X / "all.json")}


def layout(sid):
    out = scene_file(sid)
    if out.exists():
        return read_scene(sid)
    generated = sid - 36600
    oid = plan["ids"][generated]
    identity = roster[oid]
    choices = plan["options"][oid]
    split = "train" if sid < 57600 else "internal" if sid < 57850 else "official"
    if identity["role"] != split:
        raise ValueError((sid, oid, split))
    if split == "train":
        assert not identity["exclude"] or (
            identity.get("repaired") and identity["exclude"] == ["no_geometry"]
        )
        assert oid not in official_test
    if split == "official":
        assert oid in official_test
    base = np.random.default_rng([5173, sid])
    container = str(base.choice(list(NAMES)))
    mode = str(
        base.choice(
            [
                "scatter",
                "grid",
                "line",
                "ring",
                "cluster",
                "mixed",
                "single",
                "single",
                "single",
                "pile",
            ]
        )
    )
    if container == "cells":
        mode = "grid"
    if container == "long":
        mode = "line"
    if container == "tray" and mode == "pile":
        mode = "single"
    count = int(base.choice([3, 4, 4, 4, 5, 6]))
    if mode == "grid":
        count = 4
    if mode == "pile":
        count = 4
    # Include the excluded mesh aliases in non-target slots only, in the evaluation compartment.
    filler = None
    if 57850 <= sid < 57850 + len(plan["context"]):
        filler = plan["context"][sid - 57850]
        if roster[filler]["sha"] == identity["sha"]:
            raise Reject("alias collision")
        mode = "grid"
        count = 4
        container = "case"
    rejections = Counter()
    for a in range(80):
        pick = choices[a % len(choices)]
        shape = container
        role = mode
        if a >= 4:
            role = "scatter"
            shape = "tray" if a % 2 == 0 else "case"
            count = 3
        pos = {"single": 1, "pile": count - 1}.get(role, 0)
        forced = {pos: pick}
        if filler:
            forced[2] = plan["options"][filler][a % len(plan["options"][filler])]
        try:
            x = propose(
                sid,
                a,
                role,
                shape=shape,
                objects=count,
                packing=0.1 if a >= 4 else float(base.uniform(0.15, 0.9)),
                library=library,
                forced=forced,
            )
            assert library[0][x["assets"][pos]]["oid"] == oid
            x.update(
                targets=[pos],
                coverage=True,
                focus=oid,
                focus_split=split,
                planned_form=mode,
                planned_bin=container,
            )
            scene, tr = settle(x, catalog=library[0])
            scene["rejected"] = dict(rejections)
            arrays(out, meta=json.dumps(scene, separators=(",", ":"), allow_nan=False), fall=tr)
            return scene
        except Reject as e:
            rejections[str(e)] += 1
    return dict(id=sid, focus=oid, error="no stable layout", rejected=rejections)


def main(start, end, workers, name):
    initialize()
    for k in range(start // 1000, (end - 1) // 1000 + 1):
        (WORK / "settled" / f"{k:03d}").mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    err = {}
    counts = Counter()
    shapes = Counter()
    causes = Counter()
    instances = 0
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        todo = {pool.submit(layout, i): i for i in range(start, end)}
        for j, f in enumerate(as_completed(todo), 1):
            sid = todo[f]
            try:
                r = f.result()
                causes.update(r.get("rejected", {}))
                if "error" in r:
                    err[sid] = r
                else:
                    counts[r["requested"]] += 1
                    shapes[r["bin"]["family"]] += 1
                    instances += r["n"]
            except Exception as e:
                err[sid] = repr(e)
                if len(err) <= 3:
                    print("EXCEPTION", sid, repr(e), flush=True)
                if len(err) > 150:
                    for v in todo:
                        v.cancel()
                    raise
            if j % 200 == 0 or j == end - start or j == 10:
                rec = dict(
                    start=start,
                    end=end,
                    done=j,
                    ok=sum(counts.values()),
                    instances=instances,
                    structures=counts,
                    containers=shapes,
                    causes=causes,
                    errors=err,
                    elapsed=round(time.monotonic() - t, 2),
                )
                save(OUT / "receipts" / (name + ".json"), rec)
                print(
                    j,
                    end - start,
                    rec["ok"],
                    instances,
                    len(err),
                    rec["elapsed"],
                    causes.most_common(3),
                    flush=True,
                )
    if err:
        raise RuntimeError(f"{len(err)} unresolved identities")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
