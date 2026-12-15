"""Reuse a measured resting facet and footprint when unrelated releases keep the body rolling."""

import copy
import json
from collections import Counter
import numpy as np
from common import arrays, save, read, OUT
from candidates import bank
from inventory import X
from scenes import scene_file, read_scene
from settle import settle, pose_drift
from placement import Reject


def run(pair):
    sid = 60000 + 2 * pair
    if all(scene_file(i).exists() for i in (sid, sid + 1)):
        return
    job = read(X / "match-targets.json")[pair]
    source = job["source"]
    raw = read_scene(source)
    assert raw["targets"] == [0] and raw["requested"] == "scatter" and raw["focus_split"] == "train"
    keys = "release assets bin n requested proposed_pose requested_gap_mm recipe attempt drop_span drop_offset coverage focus focus_split targets planned_form planned_bin".split()
    start = {k: raw[k] for k in keys if k in raw}
    rng = np.random.default_rng(pair)
    rejected = Counter()
    for j in range(100):
        x = copy.deepcopy(start)
        x["bin"]["height"] = float(rng.uniform(0.023, 0.047))
        x["release"][-1][0] += float(rng.uniform(-0.004, 0.004))
        x.update(
            id=sid,
            p=0.22,
            source_scene=source,
            selection=job["reason"],
            pair=pair,
            fixed_instances=1,
            intervention="move_neighbours",
            stable_facet=True,
            planned_form="scatter",
            planned_bin="tray",
        )
        y = copy.deepcopy(x)
        x.update(condition="sparse", twin=sid + 1)
        y.update(
            id=sid + 1,
            condition="packed",
            twin=sid,
            p=[0.90, 0.59, 0.68, 0.55, 0.61, 0.64, 0.70, 0.74][j % 8],
        )
        for k in [x, y]:
            k["compact_goal_mm"] = round(0.35 + 80 * (1 - k["p"]) ** 2, 3)
            k["requested_gap_mm"] = k["compact_goal_mm"]
        try:
            a = settle(x, catalog=bank())
            b = settle(y, catalog=bank())
            assert a[0]["release"][0] == b[0]["release"][0]
            lo, hi = [float(min(s[0]["physics"]["neighbor_mm"][0][1:])) for s in (a, b)]
            d, t = pose_drift(*[np.array(s[0]["settled"])[:1] for s in (a, b)])
            if j < 8:
                print("control arm", j, x["p"], y["p"], lo, hi, d[0], t[0], flush=True)
            if lo < 38 or hi > 36 or lo - hi < 25 or d[0] > 0.003 or t[0] > 4:
                raise Reject("contrast")
            print("paired", pair, lo, hi, d[0], t[0], dict(rejected), flush=True)
            for (s, tr), g in zip([a, b], [lo, hi]):
                s.update(
                    pair_gap_mm=g,
                    pair_delta_mm=round(lo - hi, 3),
                    pair_shift_mm=round(float(d[0]) * 1e3, 5),
                    pair_rotation_deg=round(float(t[0]), 5),
                    rejected=(dict(rejected) if s["id"] == sid else {}),
                )
                assert not scene_file(s["id"]).exists()
                arrays(
                    scene_file(s["id"]),
                    meta=json.dumps(s, separators=(",", ":"), allow_nan=False),
                    fall=tr,
                )
            save(
                OUT / "receipts" / f"paired-facet-{pair}.json",
                dict(pair=pair, sparse=lo, packed=hi, errors=dict(rejected)),
            )
            return
        except Reject as exc:
            rejected[str(exc)] += 1
    raise RuntimeError(rejected)


if __name__ == "__main__":
    run(3144)
