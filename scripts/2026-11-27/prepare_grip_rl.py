"""Pack train-only Sharpa scenes, world-space endpoints and approach demonstrations."""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from DexGrasp.envs.dexgraspbench import build_replay, load_backend, load_config
from DexGrasp.artifacts import sha256 as digest


WORK = Path(__file__).resolve().parents[3]
DATA = WORK / "data/2026-11-18/floating_v2_frozen3824433_20261118"


def read(path):
    return json.loads(path.read_bytes())


def read_candidates(args, rows):
    """Return (row, optional generated qpos), preserving repeated candidates."""
    if args.generated:
        with np.load(args.generated) as pack:
            ids, qpos = pack["rows"], pack["qpos"]
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or qpos.shape != (len(ids), 3, 29):
            raise ValueError("Expected integer rows[N] and world-space qpos[N,3,29]")
        if not len(ids) or not np.isin(np.unique(ids), rows).all():
            raise ValueError("All generated candidates must belong to the frozen train split")
        return zip(ids, qpos)
    if not 0 < args.count <= len(rows):
        raise ValueError("count must be within the train split size")
    return ((row, None) for row in np.random.default_rng(args.seed).choice(rows, args.count, replace=False))


def prepare(args, out):
    shards = read(args.dataset / "source_manifest.json")["shards"]
    ends = np.array([s["ordinal_end_exclusive"] for s in shards])
    rows = np.load(args.dataset / "train_rows.npy", mmap_mode="r")
    order = read(args.dataset / "hand/hand_spec.json")["joint_order"]
    by_shard = defaultdict(list)
    for row, generated in read_candidates(args, rows):
        by_shard[int(np.searchsorted(ends, row, side="right"))].append((int(row), generated))
    by_scene = defaultdict(list)
    for i, candidates in by_shard.items():
        shard = shards[i]
        with h5py.File(args.source / shard["path"]) as f:
            if f.attrs["hand_spec_sha256"] != digest(args.dataset / "hand/hand_spec.json"):
                raise ValueError(f"Unexpected source hand order in {shard['path']}")
            g = f["grasps"]
            for row, generated in candidates:
                j = row - shard["ordinal_start"]
                demo = g["source_targets_world"][j]
                start, stop = g["source_pregrasp_offsets"][j:j+2]
                knots = g["source_pregrasp_qpos"][start:stop]
                if not len(knots) or not np.allclose(knots[0], demo[0]):
                    raise ValueError(f"Invalid demonstration for row {row}")
                poses = demo if generated is None else generated
                if not all(np.isfinite(a).all() and np.allclose(
                    np.linalg.norm(a[..., 3:7], axis=-1), 1, atol=1e-3
                ) for a in (demo, knots, poses)):
                    raise ValueError(f"Invalid poses in row {row}")
                scene = json.loads(g["metadata_json"][j])["scene_ref"]
                by_scene[scene].append((row, poses, demo, knots))

    bench = WORK / "reference/DexGraspBench"
    config, backend = load_config(bench), load_backend(bench)
    hand = WORK / "data/2026-11-13/simulation_assets/hand/sharpa_v2/right_kp.xml"
    manifest = dict(schema=1, split="train", dataset=str(args.dataset.resolve()),
                    train_rows_sha256=digest(args.dataset / "train_rows.npy"),
                    joint_order=order, hand_sha256=digest(hand), seed=args.seed,
                    generated_sha256=digest(args.generated) if args.generated else None, scenes=[])
    for i, (ref, records) in enumerate(sorted(by_scene.items())):
        scene_file = args.source / ref
        scene = read(scene_file)
        assets = scene["assets"]
        mesh = (scene_file.parent / assets["file_path"]["path"]).resolve()
        info = read(scene_file.parent / assets["info_path"]["path"])
        scale = scene["object_scale"][0]
        if not np.allclose(scale, scene["object_scale"]):
            raise ValueError(f"Anisotropic scale in {ref}")
        volume = info["mass"] / info["density"] * (scale / info["scale"]) ** 3
        pose = scene["object_pose_world_m"]
        replay = build_replay(backend, mesh.parents[1], scale, config.task.obj_mass / volume,
                              hand, config, pose)
        stem = f"scene_{i:06d}"
        (out / (stem + ".xml")).write_text(replay.mj_ho.spec.to_xml())
        ids, targets, demos, knots = zip(*records)
        np.savez(out / (stem + ".npz"), rows=ids, targets=targets, demos=demos,
                 knots=np.concatenate(knots), offsets=np.cumsum([0, *map(len, knots)]), object_pose=pose)
        manifest["scenes"].append(dict(stem=stem, source=ref, count=len(records)))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    source = os.environ.get("DEXGRASP_GRIP_SOURCE") or None
    p.add_argument("--source", type=Path, default=source, required=source is None,
                   help="Root containing the source HDF5 shards and scenes (default: DEXGRASP_GRIP_SOURCE)")
    p.add_argument("--dataset", type=Path, default=DATA)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--count", type=int, default=64)
    group.add_argument("--generated", type=Path, help="Train rows and decoded targets in hand_spec order")
    p.add_argument("--seed", type=int, default=27)
    args = p.parse_args()
    if args.output.exists():
        p.error("output must be a new directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "pack"
        stage.mkdir()
        prepare(args, stage)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
