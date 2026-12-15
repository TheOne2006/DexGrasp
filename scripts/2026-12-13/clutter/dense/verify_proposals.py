"""Exhaustive row and target check for the 16-candidate assistance pass."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import h5py
import numpy as np

from common import read, save, sha
from engine import J, W, V, load

AUX = J / "aux"


def validate_chunk(task):
    source, start, n = task
    sample = load(W / source / f"clutter-{start:05d}.npz")
    assert int(sample["step"]) == start and sample["model"].item() == weight
    offsets = sample["offset"]
    assert len(offsets) == n + 1 and offsets[0] == 0
    index, ctrl, err = sample["source"], sample["ctrl"], sample["error"]
    assert len(ctrl) == len(err) == len(index) == offsets[-1]
    assert ctrl.shape[1:] == (3, 29) and np.isfinite(ctrl).all()
    assert (err <= 0.003).all() and (err >= 0).all() and np.isfinite(err).all()
    assert (index >= 0).all() and (index < 16).all()
    slots = np.diff(offsets)
    assert (slots >= 0).all() and (slots <= 16).all()
    row = np.repeat(np.arange(n), slots)
    assert len(np.unique(row * 16 + index)) == len(row)
    return slots, str(sample["noise"].item())


def verify():
    global weight
    weight = read(AUX / "step_005000.json")["sha256"]
    assert weight == read(AUX / "decision.json")["trained"]
    for name in ("assist-hard", "assist-extra0", "assist-extra1"):
        assert read(AUX / f"guard/runs/{name}/result.json")["status"] == "PASS"
    with h5py.File(V / "reports/spatial.h5", "r") as h:
        positive = h["positives"][:]
        offset = h["offset"][:]
    keep = set(read(W / "train_ids.json"))
    catalog = read(V / "assets/catalog.json")
    pending = set()
    for path in (V / "scenes").glob("train-*.jsonl"):
        for r in map(json.loads, path.read_text().splitlines()):
            sid = r["id"]
            if sid in keep:
                for j, key in enumerate(r["assets"]):
                    if positive[offset[sid] + j] == 0:
                        obj = catalog[str(key)]
                        assert obj["role"] == "train"
                        pending.add((sid, j, obj["oid"]))
    original = len(pending)
    assert original == 125135
    tasks = []
    unique = set()
    for name, folder in (("train", "aid"), ("extra", "aid-extra")):
        path = W / f"aid-{name}.json"
        assert sha(path) == read(AUX / f"{name}-selection.json")["slots"]
        rows = read(path)
        for sid, j, oid in rows:
            pending.remove((sid, j, oid))
            unique.add(oid)
        tasks.extend((folder, i, min(len(rows) - i, 128)) for i in range(0, len(rows), 128))
    assert not pending
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(validate_chunk, tasks))
    counts = np.concatenate([s for s, _ in results])
    assert len({key for _, key in results}) == len(results)
    ledger = [
        read(AUX / f"{k}-candidates.json")["models"]["clutter"]
        for k in ("assist", "extra0", "extra1")
    ]
    assert all(row["checkpoint"] == weight for row in ledger)
    assert len(counts) == original and int(counts.sum()) == sum(row["eligible"] for row in ledger)
    assert original * 16 == sum(row["generated"] for row in ledger)
    report = dict(
        weight_sha256=weight,
        zero_base_slots=original,
        unique_ids=len(unique),
        chunks=len(tasks),
        candidates=len(counts) * 16,
        eligible=int(counts.sum()),
        slots_with_ik=int((counts > 0).sum()),
        eligible_per_slot=dict(sorted(Counter(map(int, counts)).items())),
        uncovered_slots=len(pending),
    )
    print(report)
    save(J / "reports/proposal-audit.json", report)


if __name__ == "__main__":
    verify()
