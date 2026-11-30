"""Freeze and scan the versioned Floating C publication, using one CPU reader."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np


FIELDS = ("dataset", "object_id", "scale_code")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, expected=None):
    raw = Path(path).read_bytes()
    digest = sha(raw)
    if expected is not None and digest != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return json.loads(raw), digest


def write(path, obj):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


def key(scene):
    return tuple(scene[field] for field in FIELDS)


def scene_id(scene):
    return sha(json.dumps(key(scene), separators=(",", ":"), ensure_ascii=False).encode())


def freeze(source, output):
    joint, joint_sha = read(source)
    old, new = joint["old_closed_cohort"], joint["new_remainder"]
    index, index_sha = read(old["index"], old["index_sha256"])
    old_manifest, old_sha = read(Path(old["root"]) / "manifest.json", index["native_manifest_sha256"])
    new_manifest, new_sha = read(Path(new["root"]) / "manifest.json", new["native_manifest_sha256"])
    old_roster = {scene_id(s): s for s in old_manifest["scenes"]}
    new_roster = {scene_id(s): s for s in new_manifest["scenes"]}
    closed = {item["scene_id"]: item for item in index["artifacts"]}
    if (len(old_roster) != joint["full_scene_count"] or len(closed) != old["scenes"]
            or len(new_roster) != new["planned_scenes"] or closed.keys() & new_roster.keys()
            or (closed.keys() | new_roster.keys()) != old_roster.keys()
            or any(old_roster[i] != s for i, s in new_roster.items())):
        raise ValueError("The two published rosters do not partition the original")
    for entry, manifest in ((old, old_manifest), (new, new_manifest)):
        if (entry["native_identity"], entry["git_sha"]) != (manifest["identity"], manifest["git_sha"]):
            raise ValueError("Version binding mismatch")

    # Take the cutoff before listing. Sealed files are atomically renamed from
    # a temporary path; use inode change time to exclude later publications.
    cutoff = datetime.now(timezone.utc)
    root = Path(new["root"])
    completion_path = Path(new["completed_index"])
    complete, complete_sha = read(completion_path) if completion_path.is_file() else (None, None)
    if complete and complete["identity"] != new["native_identity"]:
        raise ValueError("Unexpected completed publication identity")
    completed = {item["path"]: item for item in complete["artifacts"]} if complete else {}
    published = {}
    for dataset in sorted({s["dataset"] for s in new_roster.values()}):
        directory = root / "scenes" / dataset
        if directory.is_dir():
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.name.endswith(".json.gz"):
                        published[(dataset, entry.name.removesuffix(".json.gz"))] = entry
    rows = []
    for sid, scene in sorted(old_roster.items(), key=lambda pair: key(pair[1])):
        version = old if sid in closed else new
        row = dict(scene, scene_id=sid, commit=version["git_sha"], run_identity=version["native_identity"])
        if sid in closed:
            entry = closed[sid]
            if (key(entry["case"]), entry["split"], entry["git_sha"], entry["run_identity"],
                entry["attempts"]) != (key(scene), scene["split"], row["commit"], row["run_identity"],
                                       joint["attempt_budget_per_scene"]):
                raise ValueError(f"Old index metadata mismatch: {sid}")
            row.update(path=str(source.parent / entry["path"]), bytes=entry["bytes"], sha256=entry["sha256"])
        else:
            published_entry = published.get((scene["dataset"], sid))
            if published_entry is None:
                continue
            path = Path(published_entry.path)
            try:
                info = published_entry.stat()
            except FileNotFoundError:
                continue
            if info.st_ctime_ns >= int(cutoff.timestamp() * 1e9):
                continue
            entry = completed.get(str(path.relative_to(root)), {})
            if entry and entry["bytes"] != info.st_size:
                raise ValueError(f"Completed index size mismatch: {path}")
            row.update(path=str(path), bytes=info.st_size, sha256=entry.get("sha256"),
                       ctime_ns=info.st_ctime_ns)
        rows.append(row)

    def coverage(scenes):
        return [{"dataset": d, "split": s, "scenes": n} for (d, s), n in
                sorted(Counter((r["dataset"], r["split"]) for r in scenes).items())]

    write(output / "freeze.json", dict(
        source=str(source), joint_sha256=joint_sha, old_index_sha256=index_sha,
        old_manifest_sha256=old_sha, new_manifest_sha256=new_sha,
        new_completed_index_sha256=complete_sha, cutoff_utc=cutoff.isoformat(),
        attempts_per_scene=joint["attempt_budget_per_scene"], protocol=joint["protocol"],
        hand_asset_root=old_manifest["config"]["assets"]["hand"]["native_asset_root"],
        hand_spec=old_manifest["config"]["assets"]["hand"]["spec"],
        planned_coverage=coverage(old_roster.values()), sealed_coverage=coverage(rows),
        planned_objects=[{"dataset": d, "split": s, "objects": len({r["object_id"] for r in
                          old_roster.values() if r["dataset"] == d and r["split"] == s})}
                         for d, s in sorted({(r["dataset"], r["split"]) for r in old_roster.values()})],
        scenes=rows))
    print(f"Frozen {len(rows)} scenes at {cutoff.isoformat()}", flush=True)


def load_rows(scene, budget, protocol):
    path = Path(scene["path"])
    with path.open("rb") as stream:
        info = path.stat()
        raw = stream.read()
    digest = sha(raw)
    if (len(raw) != scene["bytes"] or (scene["sha256"] and digest != scene["sha256"])
            or ("ctime_ns" in scene and info.st_ctime_ns != scene["ctime_ns"])):
        raise ValueError(f"Frozen shard changed: {path}")
    payload = json.loads(gzip.decompress(raw))
    fields = ("dataset", "object_id", "scale_code", "split", "scene_id", "run_identity")
    if (payload["schema"] != "floating-controls/v1" or payload["protocol"] != protocol
            or any(payload[k] != scene[k] for k in fields) or len(payload["candidates"]) != budget):
        raise ValueError(f"Invalid scene record: {path}")
    rows = sorted(payload["candidates"], key=lambda row: row["id"])
    prefix = f"{scene['dataset']}/{scene['object_id']}/scale{scene['scale_code']}/"
    if len({r["id"] for r in rows}) != budget or any(not r["id"].startswith(prefix) for r in rows):
        raise ValueError(f"Invalid candidate IDs: {path}")
    return rows, digest


def scan(output):
    frozen, frozen_sha = read(output / "freeze.json")
    budget = frozen["attempts_per_scene"]
    directory = output / "scan"
    directory.mkdir(exist_ok=True)
    for i, scene in enumerate(frozen["scenes"]):
        target = directory / f"{i:06d}.npz"
        if target.is_file():
            with np.load(target, allow_pickle=False) as result:
                if result["freeze_sha"].item() != frozen_sha or result["scene_id"].item() != scene["scene_id"]:
                    raise ValueError(f"Stale scan cache: {target}")
            continue
        rows, digest = load_rows(scene, budget, frozen["protocol"]["protocol"])
        scores = np.full(budget, np.nan)
        poses = np.zeros((budget, 29), dtype=np.float32)
        templates = []
        missing = Counter()
        for j, row in enumerate(rows):
            evaluation = row["eval"] or {}
            score = evaluation.get("score")
            templates.append(row.get("template") or "")
            if score is None:
                init, refine = row.get("init") or {}, row.get("refine") or {}
                if not row.get("refine"):
                    reason = "init:" + str(init.get("reason") or init.get("status") or "unknown")
                elif not refine.get("success"):
                    reason = "refine:" + str(refine.get("reason") or "unknown")
                elif not evaluation:
                    reason = "evaluation:missing"
                else:
                    statuses = ",".join(sorted({str(v.get("status")) for v in
                                               evaluation.get("directions", {}).values()}))
                    reason = "evaluation:unscored:" + statuses
                missing[reason] += 1
                continue
            if not np.isfinite(score) or not 0 <= score <= frozen["protocol"]["limit_mg"]:
                raise ValueError(f"Bad S: {row['id']}")
            scores[j] = score
            poses[j] = row["controls"]["grasp"]
        if not np.isfinite(poses).all():
            raise ValueError(f"Invalid grasp control: {scene['scene_id']}")
        labels, template_codes = np.unique(templates, return_inverse=True)
        pending = target.with_suffix(".pending")
        with pending.open("wb") as stream:
            np.savez(stream, freeze_sha=frozen_sha, scene_id=scene["scene_id"], shard_sha=digest,
                     S=scores, grasp=poses, template_labels=labels, template_codes=template_codes.astype(np.uint16),
                     missing=json.dumps(missing, sort_keys=True))
        pending.replace(target)
        if (i + 1) % 100 == 0:
            print(f"Scanned {i + 1}/{len(frozen['scenes'])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "scan"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "freeze":
        if args.source is None or (args.output / "freeze.json").exists():
            parser.error("freeze requires --source and an unused output directory")
        freeze(args.source.resolve(), args.output)
    else:
        scan(args.output)


if __name__ == "__main__":
    main()
