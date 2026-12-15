"""Publish only a complete, role-safe 5M training package. No transfer of held-out labels to training."""

import os, sys, time, io, json, gzip, shutil, csv
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
import h5py, numpy as np
from common import read, save, sha, OFFICIAL
from engine import W, J, V
from dataset import NEW, REL, read_block
from basecheck import distinct
from verify import check_labels
from check_split import official_registry
from DexGrasp.data.hdf5 import ThreeStageDataset


def check(i):
    tag = i
    train = tag.startswith("train")
    path = NEW / "shards" / (tag + ".h5")
    part = NEW / "scenes" / (tag + ".jsonl")
    records = list(map(json.loads, part.read_text().splitlines()))
    with h5py.File(path, "r") as f:
        fk = check_labels(f)
        obs = f["observations"]
        g = f["grasps"]
        sid = obs["scene_id"].asstr()[:]
        slots = obs["instance"][:]
        names = obs["object_id"].asstr()[:]
        hashes = obs["source_mesh_sha256"].asstr()[:]
        targets = g["observation_index"][:]
        quiet = int(g["quiet"][:].sum())
        assert len(targets) == original[tag]
        raw = {k: g[k][:] for k in ("R", "t", "q", "observation_index")}
        ids = set(g["candidate_id"][:])
    base_n = len(targets)
    more = 0
    aid_slots = aid_novel = aid_only = 0
    if train and deltas[tag]["rows"]:
        p = NEW / "shards" / ("delta-" + tag + ".h5")
        assert sha(p) == deltas[tag]["sha256"]
        with h5py.File(p, "r") as h:
            fk = max(fk, check_labels(h))
            g = h["grasps"]
            added = g["observation_index"][:]
            more = len(added)
            assert h.get("observations", getlink=True).filename == path.name
            assert more == deltas[tag]["rows"] and not ids.intersection(g["candidate_id"][:])
            assert np.isfinite(h["evidence/metrics"][:]).all()
            assert np.allclose(np.linalg.norm(h["evidence/wrist_quat"][:], axis=2), 1, atol=2e-6)
            quiet += int(g["quiet"][:].sum())
            assist = g["source"][:] == b"Clutter-J2"
            assert np.array_equal(assist, h["evidence/source"][:] <= -2000000)
            assisted = set(added[assist])
            aid_slots = len(assisted)
            aid_novel = len(assisted - set(targets))
            aid_only = len(assisted - set(targets) - set(added[~assist]))
            merged = {k: np.concatenate((v, g[k][:])) for k, v in raw.items()}
            assert len(distinct(merged)) == base_n + more, tag
            targets = merged["observation_index"]
    counts = np.bincount(targets, minlength=len(names))
    ids = set(names[targets])
    used = set()
    solved = 0
    n = 0
    for r in records:
        scene = r["id"]
        assert (
            (scene in keep) == train
            and scene not in excluded
            and r.get("source_scene") not in excluded
        )
        assert r["observation_begin"] == n
        indices = set(r.get("targets", range(r["n"])))
        if train:
            assert indices == set(range(r["n"]))
        for j, k in enumerate(r["assets"]):
            assert slots[n + j] == j and sid[n + j] == f"C{scene:06d}"
            row = inventory[names[n + j]]
            asset = catalog[str(k)]
            assert row["oid"] == asset["oid"] and row["sha"] == asset["sha"] == hashes[n + j]
            if j in indices:
                used.add(row["oid"])
                assert row["role"] == ("train" if train else "official")
                if train:
                    assert not any(row[feature] in forbidden[feature] for feature in forbidden)
            else:
                assert not counts[n + j]
        n += r["n"]
        solved += int(counts[r["observation_begin"] : n].sum() > 0)
    assert n == len(names)
    return (
        tag,
        ids,
        used,
        fk,
        dict(
            labels=base_n + more,
            extra=more,
            scenes=len(records),
            observations=n,
            quiet=quiet,
            solved_scenes=solved,
            solved_targets=int((counts > 0).sum()),
            aid_slots=aid_slots,
            aid_novel=aid_novel,
            aid_only=aid_only,
        ),
    )


def verify_data(goal=None):
    global keep, excluded, forbidden, inventory, original, deltas, catalog
    keep = set(read(W / "train_ids.json"))
    excluded = set(read(W / "experimental.json")["smoke"])
    original = read(W / "base-parts.json")
    deltas = read(W / "delta-parts.json")
    inventory = {r["oid"]: r for r in read(NEW / "assets/inventory.json")}
    catalog = read(NEW / "assets/catalog.json")
    registry = read(NEW / "reports/official-objects.json")
    assert registry == official_registry(OFFICIAL, 12)
    forbidden = {k: {v[k] for v in registry["records"]} for k in ["oid", "sha", "geom"]}
    counts = {k: Counter() for k in ["train", "test"]}
    active = {k: set() for k in counts}
    passing = {k: set() for k in counts}
    peak = 0.0
    with ProcessPoolExecutor(20, mp_context=get_context("fork")) as pool:
        for tag, ids, used, error, metrics in pool.map(check, sorted(original), chunksize=2):
            split = tag.split("-")[0]
            peak = max(peak, error)
            active[split].update(used)
            passing[split].update(ids)
            counts[split].update(metrics)
    for k in counts:
        counts[k].update(target_ids=len(active[k]), with_positives=len(passing[k]))
    assert active["test"] == forbidden["oid"] and not active["test"] & active["train"]
    if goal is None:
        goal = read(W / "sealed-plan.json")["training_rows"]
    assert counts["train"]["scenes"] == len(keep) and counts["train"]["labels"] == goal
    assert counts["test"]["labels"] == 3593 and counts["test"]["scenes"] == 2150
    return dict(
        splits=counts,
        excluded_scenes=len(excluded),
        test_id_overlap=0,
        test_sha_overlap=0,
        test_geom_overlap=0,
        fk_max_error=peak,
        duplicate_grasps_per_slot=0,
        delta_blocks=sum(v["rows"] > 0 for v in deltas.values()),
    )


def indexes():
    for split in ("train", "test"):
        dst = NEW / "splits" / (split + ".jsonl")
        tmp = dst.with_suffix(".part")
        with tmp.open("w", buffering=2**20) as out:
            for tag, num in sorted(original.items()):
                if not tag.startswith(split + "-"):
                    continue
                for prefix, n in [("", num), ("delta-", deltas.get(tag, {}).get("rows", 0))]:
                    stem = '{"shard":"shards/' + prefix + tag + '.h5","grasp_index":'
                    for i in range(n):
                        out.write(stem + str(i) + "}\n")
        tmp.replace(dst)


def smoke(root, goal):
    result = {}
    for split in ["train", "test"]:
        ds = ThreeStageDataset(
            root,
            split,
            0.2,
            training_only=True,
            batched_tensors=True,
            environment_only=True,
            condition_keys=("object_points", "scene_points", "grasp_direction_cmd", "h32"),
        )
        try:
            keys = [0, 1, len(ds) // 2, len(ds) - 1]
            if split == "train":
                offset = 0
                for tag, qty in sorted(original.items()):
                    if not tag.startswith("train-"):
                        continue
                    offset += qty
                    if deltas[tag]["rows"]:
                        keys.extend([offset, offset - 1, offset, 0])
                        break
                assert ds.rows[offset]["shard"].startswith("shards/delta-train-")
            batch = ds.__getitems__(keys)
            for pos, i in enumerate(keys):
                b = ds[i]
                assert b["condition"]["object_points"].shape == (1024, 3) and b["condition"][
                    "scene_points"
                ].shape == (1024, 3)
                for k, t in b["condition"].items():
                    np.testing.assert_allclose(
                        t.numpy(), batch["condition"][k][pos].numpy(), atol=1e-6
                    )
                np.testing.assert_allclose(
                    b["keypoints_gt"].numpy(), batch["keypoints_gt"][pos].numpy(), atol=1e-6
                )
            result[split] = len(ds)
        finally:
            ds.close()
    assert result == dict(train=goal, test=3593)
    return result


def finish():
    if REL.exists():
        raise FileExistsError(REL)
    dirs = read(W / "sealed-plan.json")
    assert dirs["selection"] == "all_verified"
    expected = dirs["training_rows"]
    report = verify_data(expected)
    indexes()
    print("checked roles, grasps and FK", report, flush=True)
    report["readers"] = smoke(NEW, expected)
    report["new_sources"] = dict(
        sum((Counter(v.get("sources", {})) for v in deltas.values()), Counter())
    )
    report["physical_train_total"] = dirs["total"] + read(W / "base-unique.json")["unique"]
    assert report["physical_train_total"] == expected
    assert report["splits"]["train"]["extra"] == dirs["total"]
    report["selection"] = "all_verified"
    report["discarded_by_quota"] = 0
    report["phases"] = dirs["phases"]
    report["storage"] = read(J / "receipts/inputs-ready.json")
    report["screening_qa"] = read(J / "reports/countercheck.json")
    report["auxiliary_comparison"] = read(J / "aux/decision.json")
    report["proposal_audit"] = read(J / "reports/proposal-audit.json")
    assert report["proposal_audit"]["weight_sha256"] == report["auxiliary_comparison"]["trained"]
    assert report["proposal_audit"]["uncovered_slots"] == 0
    assert sum(report["new_sources"].values()) == report["splits"]["train"]["extra"]
    assert report["splits"]["train"]["aid_slots"] == report["splits"]["train"]["aid_novel"]
    report["storage"]["new_shards_bytes"] = sum(row.get("size", 0) for row in deltas.values())
    from outcomes import compare

    compare(NEW, NEW / "reports", report)
    save(NEW / "reports/verification.json", report)
    for name in (
        "POINTS.md",
        "countercheck.csv",
        "countercheck.json",
        "cloud-and-screen.json",
        "screen-examples.csv",
        "depth-check.json",
        "MODEL.md",
        "proposal-audit.json",
        "early-production.json",
        "replay-assist.json",
        "paired.csv",
        "paired-trials.csv.gz",
        "model-groups.json",
    ):
        shutil.copyfile(J / "reports" / name, NEW / "reports" / name)
    for name in ("plan", "experimental", "base-unique", "train_ids"):
        shutil.copyfile(W / (name + ".json"), NEW / "reports" / (name + ".json"))
    code = NEW / "code"
    from dataset import link

    for name in (
        "world.py",
        "containers.py",
        "build_native.sh",
        "playback.py",
        "replay.cpp",
        "requirements.txt",
    ):
        link(V / "code" / name, code / name)
    for p in (V / "code/pipeline").rglob("*"):
        if p.is_file() and p.suffix in (".py", ".sh", ".cpp", ".md"):
            link(p, code / p.relative_to(V / "code"))
    dense = code / "pipeline/dense"
    dense.mkdir(exist_ok=True, parents=True)
    for p in Path(__file__).parent.iterdir():
        if p.suffix in (".py", ".sh", ".md"):
            shutil.copyfile(p, (code if p.name == "replay_delta.py" else dense) / p.name)
    for name in ("clutter_dense_worker.py", "clutter_assist_worker.py"):
        shutil.copyfile(Path("DexGrasp/data/generation/jobs") / name, code / "pipeline/jobs" / name)
    reports = NEW / "reports/aux"
    reports.mkdir(exist_ok=True)
    for label in (
        "training-index",
        "decision",
        "trained",
        "step_005000",
        "comparison-gpu",
        "train-selection",
        "internal-selection",
        "extra-selection",
        "assist-candidates",
        "extra0-candidates",
        "extra1-candidates",
    ):
        name = label + ".json"
        shutil.copyfile(J / "aux" / name, reports / name)
    shutil.copyfile(J / "aux/metrics.jsonl", reports / "metrics.jsonl")
    shutil.copyfile("config/models/loop/Tabletop_J2_1024.json", reports / "model-config.json")
    copy_model = (
        Path(os.environ["DATA"]).parent.parent
        / "checkpoints/2026-12-13/clutter-j2-aux/step_005000.pt"
    )
    assert sha(copy_model) == report["auxiliary_comparison"]["trained"]
    link(copy_model, NEW / "models/clutter-j2.pt")
    from replay_delta import replay

    first = next(k for k in sorted(deltas) if deltas[k]["rows"])
    example = replay(NEW, "delta-" + first + ".h5", 0, W / "replay.so")
    assert example["success"] and example["metrics_float32_match"]
    save(
        NEW / "reports/portable-replay.json",
        dict(shard="delta-" + first + ".h5", index=0, results=example),
    )
    summary = (
        (J / "README.md")
        .read_text()
        .replace("{TRAIN_COUNT}", f"{expected:,}")
        .replace("{EXTRA_COUNT}", f"{dirs['total']:,}")
    )
    (NEW / "README.md").write_text(summary)
    save(
        NEW / "reports/selection.json",
        dict(
            policy="all_verified",
            scale=dirs["target_scale"],
            retained=expected,
            removed_by_quota=0,
            counts_by_block=dirs["rows"],
        ),
    )
    save(
        NEW / "data-config.json",
        dict(
            dataset_format="data_v2",
            dataset_root=str(REL),
            hand_spec=str(REL / "hand/hand_spec.json"),
        ),
    )
    save(
        NEW / "manifest.json",
        dict(
            schema="clutter-5m-v1",
            state="ready",
            selection="all_verified",
            dataset_format="data_v2",
            counts=report["splits"],
            observation_links="relative HDF5 external links into the sibling base shard inside this same directory",
            original_sha256=sha(V / "SHA256SUMS"),
            controlled_source="clutter-v2",
            training_scenes=sorted(keep),
            evaluation="synthetic scenes with official test targets, unchanged",
            index="splits/train.jsonl",
        ),
    )
    parts = sorted(p for p in NEW.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    assert not any(
        p.is_symlink() or p.name.startswith(".") or p.suffix in (".tmp", ".part", ".pyc")
        for p in parts
    )
    with ThreadPoolExecutor(16) as pool:
        rows = [(digest, str(p.relative_to(NEW))) for p, digest in zip(parts, pool.map(sha, parts))]
    (NEW / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for digest, name in rows))
    if REL.exists() or REL.is_symlink():
        raise FileExistsError(REL)
    NEW.rename(REL)
    with ThreadPoolExecutor(16) as pool:
        assert all(
            actual == v[0]
            for actual, v in zip(pool.map(sha, (REL / name for _, name in rows)), rows)
        )
    assert smoke(REL, expected) == report["readers"]
    save(
        J / "receipts/ready.json",
        dict(
            sha256=sha(REL / "SHA256SUMS"),
            verified_files=len(rows),
            training=report["splits"]["train"],
        ),
    )


if __name__ == "__main__":
    finish()
