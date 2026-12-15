"""Validate the cross-linked V2 bundle, publish by same-volume rename, then independently read every member."""

import os
import sys
import time
import gzip
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from common import STAGE, OUT, WORK, OFFICIAL, read, save, sha
from seal import files, ledger
from partitions import blocks, filename, END


def validate(root, d):
    m = read(root / "manifest.json")
    q = read(root / "reports/quality.json")
    s = read(root / "reports/target-isolation.json")
    a = read(root / "reports/validation.json")
    actual = Counter()
    for group in ("train", "internal", "test"):
        raw = (
            root / "reports/internal-holdout.jsonl"
            if group == "internal"
            else root / "splits" / (group + ".jsonl")
        )
        assert m[group] == q[group]["totals"] and sum(1 for _ in raw.open()) == m[group]["positive"]
        actual.update(m[group])
        for field in ("positive", "trials", "scenes", "instances", "targets"):
            assert (
                s["splits"][group]["totals"]["attempts" if field == "trials" else field]
                == m[group]["attempts" if field == "trials" else field]
            )
    assert dict(actual) == m["summary"] == q["combined"]
    assert actual["scenes"] == END and m["matched_pairs"] * 2 + m["core_layouts"] == END
    assert actual["instances"] - actual["targets"] == 7789
    assert (
        sum(1 for _ in (root / "reports/no_verified_scene_ids.txt").open())
        == END - actual["solved_scene"]
    )
    for field in ("proposed", "positive"):
        assert all(v == 0 for v in s["splits"]["train"][field]["official_overlap"].values())
    assert s["splits"]["test"]["proposed"]["distinct"]["oid"] == s["official_reference"]["oid"] == 2139
    assert len(s["context_only_alias_ids"]) == 42 and all(
        v == 0 for v in s["cross_split_target_overlap"].values()
    )
    assert m["shard_count"] == END // 50 == 1440 and m["indexed_shard_count"] == 1423
    for folder in ("rollouts", "interventions", "scenes", "shards"):
        assert len([p for p in d if p.startswith(folder + "/")]) == END // 50, folder

    def checked_steps(start):
        tag = filename(start)
        audit = read(WORK / "audit" / (tag + ".json"))
        for name, v in audit["hashes"].items():
            assert d[name][2] == v, ("invalid", tag, name)
        assert (
            d["interventions/" + tag + ".h5"][2] == read(WORK / "web-audit" / (tag + ".json"))["sha256"]
        )
        return 1

    with ThreadPoolExecutor(18) as pool:
        assert sum(pool.map(checked_steps, blocks())) == 1440
    geos = read(root / "assets/geometry.json")
    assert len(geos) == 27841
    for g in geos:
        assert d["assets/objects/" + g["sha"] + ".npz"][2] == g["bundle_sha256"]
    inv = read(root / "assets/inventory.json")
    assert len(inv) == len({r["oid"] for r in inv}) == 27975
    assert len({r["sha"] for r in inv}) == len(geos) and all(r["title"] for r in inv)
    assert {r["sha"] for r in inv} == {r["sha"] for r in geos}
    with gzip.open(root / "reports/object_instances.csv.gz", "rt") as fh:
        assert sum(1 for _ in fh) == actual["instances"] + 1
    assert sum(1 for _ in (root / "reports/scenes.csv").open()) == END + 1
    assert sum(1 for _ in (root / "reports/matched.csv").open()) == m["matched_pairs"] + 1
    assert read(root / "reports/matched.json")["counts"]["pairs"] == 6000
    for subset in ("no-nc-train", "quiet-train"):
        sub = read(root / "reports/subsets" / (subset + ".json"))
        assert d[f"reports/subsets/{subset}.jsonl"][2] == sub["sha256"]
        assert sub["official_test_overlap"] == 0 and sub["examined"] == m["train"]["positive"]
        if subset == "quiet-train":
            assert sub["rows"] == m["train"]["quiet"]
    for k, name in [("primary", "proposals"), ("directional", "directed"), ("refined", "refinements")]:
        f = read(OUT / "receipts" / ("bank-" + k + "-v2.json"))
        assert d["assets/" + name + ".h5"][2] == f["sha256"]
    assert a["native_reexecution"]["total"]["scenes"] == END
    assert a["native_reexecution"]["assets"] == 41277
    assert a["web"]["scenes"] == END and a["web"]["attempts"] == actual["attempts"]
    assert a["browser"]["passed"] and a["project_tests_passed"] >= 66 and a["role_tests_passed"] == 4
    assert sum(1 for _ in (root / "reports/objects.csv").open()) == 27976
    assert m["train"]["instances"] == m["train"]["targets"]
    for name, expected in a["lookup_hashes"].items():
        assert sha(Path(os.environ["WEB"]) / name) == expected, (
            name,
            "live viewer differs from QA record",
        )
    for req in [
        "README.md",
        "SCHEMA.md",
        "code/README.md",
        "code/inspect_scene.py",
        "code/subset.py",
        "code/make_scene.py",
        "code/query.py",
        "code/check_split.py",
        "code/replay_audit.py",
        "code/pipeline/batch.py",
        "code/viewer/objects.jsx",
        "code/viewer/pairs.jsx",
        "reports/RESULTS.md",
        "reports/viewer/paired.png",
        "reports/viewer/objects.png",
        "reports/training-audit.json",
    ]:
        assert d[req][0] > 0, req
    snapshot = read(OUT / "receipts/source-bundle-v2.json")
    for rel, key in snapshot.items():
        assert d["code/" + rel][2] == key, rel
    cfg = read(root / "data-config.json")
    assert cfg["dataset_root"] == os.environ["RELEASE"] and cfg["dataset_format"] == "data_v2"
    print("Data, role, source, spatial, mesh and viewer checks agree", flush=True)


def native_audit(root):
    from DexGrasp.data.audit_receipt import verified_identity

    ident = verified_identity(
        root,
        0.2,
        root / "reports/training-audit.json",
        dataset_format="data_v2",
        official_test_root=OFFICIAL,
    )
    m = read(root / "manifest.json")
    assert ident["samples"] == {k: m[k]["positive"] for k in ("train", "test")}
    assert len(ident["shard_stats"]) == m["indexed_shard_count"]
    print("Training receipt verified", ident["samples"], flush=True)


def main(mode):
    receipt = OUT / "receipts" / "seal-cache-v2.json"
    dest = Path(os.environ["RELEASE"])
    t = time.monotonic()
    if mode == "prepare":
        assert STAGE != dest and not dest.exists()
        rows = ledger(STAGE, files(STAGE))
        save(receipt, rows)
        print("hashed", len(rows), "entries", round(time.monotonic() - t, 2))
        return
    if mode == "publish":
        if dest.exists() or dest.is_symlink() or STAGE.parent != dest.parent:
            raise RuntimeError("destination must be new and on the same volume")
        native_audit(STAGE)
        m = read(STAGE / "manifest.json")
        m.update(
            state="ready",
            training_receipt="reports/training-audit.json",
            sha256="SHA256SUMS",
            isolation="reports/target-isolation.json",
        )
        save(STAGE / "manifest.json", m)
        rows = ledger(STAGE, files(STAGE), read(receipt) if receipt.exists() else None)
        validate(STAGE, rows)
        text = "".join(f"{value[2]}  {rel}\n" for rel, value in rows.items())
        tmp = STAGE / "checksum.tmp"
        tmp.write_text(text)
        tmp.replace(STAGE / "SHA256SUMS")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        STAGE.rename(dest)
        print("Published", dest, len(rows), "entries", round(time.monotonic() - t, 2), flush=True)
        return
    if mode != "verify":
        raise ValueError(mode)
    native_audit(dest)
    paths = files(dest)
    by_path = {line[66:]: line[:64] for line in (dest / "SHA256SUMS").read_text().splitlines()}
    assert paths == sorted(by_path)
    rows = ledger(dest, paths)
    assert all(by_path[k] == value[2] for k, value in rows.items())
    validate(dest, rows)
    assert read(dest / "manifest.json")["state"] == "ready"
    result = dict(
        bytes=sum(v[0] for v in rows.values()) + (dest / "SHA256SUMS").stat().st_size,
        files=len(rows) + 1,
        verified=len(rows),
        index_hash=sha(dest / "SHA256SUMS"),
        manifest_hash=sha(dest / "manifest.json"),
        seconds=round(time.monotonic() - t, 2),
    )
    save(OUT / "receipts/released-v2.json", result)
    print("Independent full reread", result)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks must be enabled")
    main(sys.argv[1])
