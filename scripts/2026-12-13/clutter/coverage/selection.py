"""Prioritize distinct unsolved training focuses. Never use a held-out result to choose a training object."""

import sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np
from common import OUT, read, save
from scenes import read_scene
from inventory import X, official_test


def item(sid):
    s = read_scene(sid)
    assert 36600 <= sid < 57600 and s["focus_split"] == "train"
    j = s["targets"][0]
    return dict(oid=s["focus"], source=sid, asset=s["assets"][j], slot=j)


def main(limit):
    prefix = [40, 41, 42, 43, 44, 45, 46, 48, 49]  # top47 includes only evaluation and is never loaded
    ids = []
    seen = set()
    attempted = set()
    for k in prefix:
        path = OUT / "receipts" / f"top{k}-local.json"
        if not path.exists():
            break
        split = read(OUT / "receipts" / f"top{k}-mine.json")
        assert split["start"] >= 36600 and split["end"] <= 57600
        group = read(path)["unresolved"]
        assert set(group) <= set(range(split["start"], split["end"]))
        ids.extend(group)
        attempted.update(range(split["start"], split["end"]))
    if limit == 6000:
        assert len(attempted) == 21000
    inv = {q["oid"]: q for q in read(X / "all.json")}
    plans = []
    with ThreadPoolExecutor(12) as ex:
        for r in ex.map(item, ids):
            k = r["oid"]
            assert k not in official_test and inv[k]["role"] == "train"
            if k not in seen:
                seen.add(k)
                plans.append({**r, "reason": "missed_focus"})
        if len(plans) < limit:
            assert len(attempted) == 21000
            draws = np.random.default_rng(813).permutation(sorted(attempted - set(ids)))[
                : limit - len(plans) + 200
            ]
            for r in ex.map(item, draws.tolist()):
                if len(plans) >= limit:
                    break
                k = r["oid"]
                if k in seen:
                    continue
                assert k not in official_test and inv[k]["role"] == "train"
                seen.add(k)
                plans.append({**r, "reason": "reference_focus"})
    assert len(plans) >= limit
    selected = plans[:limit]
    path = X / "match-targets.json"
    if path.exists():
        existing = read(path)
        assert existing == selected[: len(existing)], "Cannot overwrite a previously committed pairing"
    save(path, selected)
    print(
        len(selected),
        Counter(a["reason"] for a in selected),
        "unresolved opportunities",
        len(ids),
        "left",
        len(plans) - limit,
        flush=True,
    )
    save(
        OUT / "receipts" / ("paired-selection-" + str(limit) + ".json"),
        dict(
            proposed=len(selected),
            sources=len(attempted),
            focus_missed=len(ids),
            counts=Counter(a["reason"] for a in selected),
            left=max(0, len(plans) - limit),
        ),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
