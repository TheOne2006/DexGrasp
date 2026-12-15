"""Select only production tasks. Bind each candidate to a single training geometry and scale."""

import json, os, hashlib, io, shutil
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from common import read, save, sha, CKPT, OFFICIAL, ROOTS
from partitions import blocks, filename

W, V, J, X, O = [Path(os.environ[k]) for k in ("W", "V2", "JOB", "X", "OUT")]


def signature(s):
    return hashlib.sha256(
        json.dumps([s["bin"], s["assets"], s["settled"]], sort_keys=True).encode()
    ).hexdigest()


def main():
    m = read(V / "manifest.json")
    assert m["state"] == "ready"
    assert sha(V / "SHA256SUMS") == read(O / "receipts/released-v2.json")["index_hash"]
    ref = read(V / "reports/official-objects.json")
    for k in ROOTS:
        assert sha(OFFICIAL / k / "valid_split/test.json") == ref["official_test_sha256"][k]
    reject = {k: {r[k] for r in ref["records"]} for k in ["oid", "sha", "geom"]}
    inv = {o["oid"]: o for o in read(V / "assets/inventory.json")}
    bank = read(V / "assets/catalog.json")
    old = read(X / "combined/bank.json")
    original = read(O / "coverage-gpu/combined/receipts/clouds.json")
    assert (
        sha(X / "combined/clouds.npy") == original["sha"]
        and sha(X / "combined/bank.json") == original["index_sha"]
    )
    assert sha(CKPT) == original["weights"]
    assert "Done 36600 37100" in (O / "logs/x-pack-pilot.log").read_text()
    smoke = set(range(600)) | set(range(36600, 37100))
    pilots = set()
    for stem in [X / "mixture", X / "pilot", X.parent / "layout-calibration/000"]:
        for f in stem.glob("*.npz"):
            with np.load(io.BytesIO(f.read_bytes())) as data:
                pilots.add(signature(json.loads(data["meta"].item())))
    for block in blocks("train"):
        if block < 60000:
            continue
        for ln in (V / "scenes" / (filename(block) + ".jsonl")).read_text().splitlines():
            obj = json.loads(ln)
            if obj.get("source_scene") in smoke or signature(obj) in pilots:
                smoke.update([obj["id"], obj["twin"]])
    counts = Counter()
    exclude = Counter()
    poses = defaultdict(list)
    meta = []
    used = set()
    dups = set()
    all_train = []
    for a in blocks("train"):
        tag = filename(a)
        seq = [json.loads(x) for x in (V / "scenes" / (tag + ".jsonl")).read_text().splitlines()]
        assert len(seq) == 50
        for s in seq:
            assert s["split"] == "train" and s["n"] == s["tally"]["targets"]
            sid = s["id"]
            if signature(s) in pilots:
                dups.add(sid)
            if sid in smoke:
                exclude.update(positive=s["tally"]["positive"], targets=s["n"], scenes=1)
                continue
            all_train.append(sid)
            counts.update(positive=s["tally"]["positive"], targets=s["n"], scenes=1)
            for key, q in zip(s["assets"], s["settled"]):
                poses[key].append(q[3:])
    # Identical experimental geometry must be excluded as well.
    print("old pilot intersections", len(dups), sorted(dups - smoke)[:12], flush=True)
    assert dups <= smoke
    save(W / "experimental.json", dict(duplicates=sorted(dups), smoke=sorted(smoke)))
    train_ids = set()
    for k in sorted(poses, key=lambda k: (-len(poses[k]), k)):
        r = bank[str(k)]
        o = inv[r["oid"]]
        assert (
            o["role"] == r["role"] == "train"
            and r["sha"] == o["sha"]
            and all(o[b] not in reject[b] for b in reject)
        )
        assert all(old[k][name] == r[name] for name in ("key", "oid", "sha", "scale"))
        train_ids.add(o["oid"])
        meta.append(
            dict(asset=k, oid=o["oid"], sha=r["sha"], scale=r["scale"], instances=len(poses[k]))
        )
    assert counts["positive"] + exclude["positive"] == m["train"]["positive"]
    save(W / "train_ids.json", all_train)
    keys = [r["asset"] for r in meta]
    selected = np.load(X / "combined/clouds.npy")[keys]
    assert np.isfinite(selected).all() and selected.shape == (len(keys), 1024, 3)
    np.save(W / "clouds.npy", selected)
    directions = np.empty((len(keys), 12, 3), "f4")
    for j, k in enumerate(keys):
        rng = np.random.default_rng([51003, k])
        q = np.array(poses[k])[rng.integers(0, len(poses[k]), size=12)]
        az = rng.random(12) * np.pi * 2
        tilt = np.deg2rad([0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 65])
        vec = np.c_[np.cos(az) * np.sin(tilt), np.sin(az) * np.sin(tilt), -np.cos(tilt)]
        directions[j] = Rotation.from_quat(q, scalar_first=True).inv().apply(vec)
    np.save(W / "directions.npy", directions)
    save(W / "bank.json", meta)
    save(
        J / "receipts/clouds.json",
        dict(
            rows=len(keys),
            sha=sha(W / "clouds.npy"),
            directions=sha(W / "directions.npy"),
            index_sha=sha(W / "bank.json"),
            weights=sha(CKPT),
        ),
    )
    plan = dict(
        base=counts,
        excluded=exclude,
        eligible_ids=len(train_ids),
        pairs=len(keys),
        target=5_000_000,
        extra_target=5_000_000 - counts["positive"],
        first=all_train[0],
        end=all_train[-1],
        registry=sha(V / "reports/official-objects.json"),
        source=sha(V / "SHA256SUMS"),
    )
    save(W / "plan.json", plan)
    print(plan, flush=True)


if __name__ == "__main__":
    main()
