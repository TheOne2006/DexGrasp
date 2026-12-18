"""Create one or more Clutter scenes from the shipped training assets and bounded hand proposals."""

import argparse
import time
import multiprocessing as mp
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "pipeline"))
sys.path.insert(0, str(HERE))
from containers import NAMES  # noqa: E402 -- use the bundled geometry module


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, required=True, help="new output folder, outside the immutable release"
    )
    p.add_argument(
        "--structure",
        choices=[
            "scatter",
            "grid",
            "line",
            "cluster",
            "ring",
            "mixed",
            "single",
            "bridge",
            "fan",
            "chain",
            "lean",
            "wedge",
            "pile",
        ],
        default="bridge",
    )
    p.add_argument("--container", choices=sorted(NAMES), default="handles")
    p.add_argument("--objects", type=int, default=6, choices=range(3, 13))
    p.add_argument("--packing", type=float, help="planar tightness in [0,1]")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--target", help="foreground training ID from the object atlas")
    p.add_argument("--background", help="one object ID, including a held-out ID, used only as context")
    p.add_argument(
        "--scale",
        choices=["005", "008", "011", "014", "017", "020"],
        help="optional scale for the requested ID",
    )
    p.add_argument(
        "--budget",
        type=int,
        choices=range(17),
        default=8,
        help="dynamic trials per object, 0 for layout only",
    )
    p.add_argument("--count", type=int, default=1, help="number of consecutive seeds to generate")
    p.add_argument("--workers", type=int, default=4, help="CPU processes used when count > 1")
    a = p.parse_args()
    if a.count < 1 or a.workers < 1:
        p.error("--count and --workers must be positive")
    if a.scale and not a.target:
        p.error("--scale requires --target")
    if a.out.exists() or a.out.resolve().is_relative_to(ROOT):
        p.error("give a new output directory outside the release")
    if a.seed < 0:
        p.error("seed must be nonnegative")
    if a.packing is not None and (
        not 0 <= a.packing <= 1
        or a.structure not in ("scatter", "grid", "line", "cluster", "ring", "mixed")
    ):
        p.error("--packing controls horizontal arrangements only")
    if a.structure == "grid" and a.objects not in (4, 6, 8, 9, 12):
        p.error("rectangular grids require 4,6,8,9 or 12 items")
    if a.container == "cells" and a.structure != "grid":
        p.error("use --structure grid for the four-cell tray")
    if (
        a.container == "divider"
        and a.structure in ("wedge", "chain", "fan", "bridge")
        and a.objects < 4
    ):
        p.error(
            "place the three support-related objects together and a fourth in the other compartment"
        )
    if not __debug__:
        p.error("leave validation checks enabled")
    return p, a


def prepare(p, a):
    from common import read
    from placement import role_groups

    context_slot = None
    with gzip.open(ROOT / "assets/placements.json.gz", "rt") as f:
        profiles = json.load(f)
    bank = {int(i): v for i, v in read(ROOT / "assets/catalog.json").items()}
    catalog = {k: v for k, v in bank.items() if v["split"] == "train"}
    protected = read(ROOT / "reports/official-objects.json")["records"]
    forbidden_id = {x["oid"] for x in protected}
    forbidden_mesh = {x["sha"] for x in protected}
    forbidden_geom = {x["geom"] for x in protected}
    reserved = {x["oid"] for x in read(ROOT / "assets/inventory.json") if x["geom"] in forbidden_geom}
    if any(
        v["oid"] in forbidden_id or v["sha"] in forbidden_mesh or v["oid"] in reserved
        for v in catalog.values()
    ):
        raise ValueError("protected ID or geometry in the generator's foreground bank")
    if any(p["i"] not in catalog for p in profiles):
        raise ValueError("non-training placement profile")
    eligible = {
        k for k, v in catalog.items() if v["oid"] == a.target and (not a.scale or v["scale"] == a.scale)
    }
    candidates = [p for p in profiles if p["i"] in eligible]
    if a.target and not candidates:
        p.error("requested ID and scale must be present in the training-only placement bank")
    request_slot = {"single": 1, "chain": 2, "fan": 1, "pile": a.objects - 1}.get(a.structure, 0)
    groups = role_groups(catalog, profiles)
    contexts = []
    if a.background:
        contexts = [v for v in profiles if catalog[v["i"]]["oid"] == a.background]
        if not contexts:
            with gzip.open(ROOT / "assets/context-poses.json.gz", "rt") as f:
                contexts = json.load(f).get(a.background, [])
        if not contexts:
            p.error("unknown background object ID")
        if a.target and bank[candidates[0]["i"]]["sha"] == bank[contexts[0]["i"]]["sha"]:
            p.error("target and background must have distinct geometry")
        # Add only to the exact-ID lookup, never the random placement groups.
        for row in contexts:
            k = row["i"]
            assert bank[k]["oid"] == a.background
            catalog[k] = bank[k]
        context_slot = a.objects - 1
        if a.target and context_slot == request_slot:
            context_slot -= 1

    return groups, request_slot, candidates, context_slot, contexts


@lru_cache(maxsize=1)
def bank_handle():
    # Open HDF5 only in the process that will read it, never share it across fork.
    h = h5py.File(ROOT / "assets/proposals.h5", "r")
    return h, {int(k): i for i, k in enumerate(h["key"][:])}, h["offset"][:]


@lru_cache(maxsize=384)
def control_pool(asset):
    from pack import A
    from verify import fk_batch
    from world import rotation

    h, keys, offsets = bank_handle()
    slot = keys[asset]
    first, last = offsets[slot : slot + 2]
    ctrl = h["ctrl"][first:last]
    if not len(ctrl):
        raise ValueError(f"no proposal for {asset}")
    flat = ctrl.reshape(-1, 29).astype(float)
    rot = rotation(flat[:, 3:7]).as_matrix() @ A
    kp = fk_batch(flat[:, 7:]) @ rot.swapaxes(-1, -2) + flat[:, None, :3]
    return ctrl, kp.reshape(-1, 3, 21, 3), h["priority"][first:last], h["source"][first:last]


def generate(number):
    from batch import store_scene, summarize
    from candidates import attempt
    from common import save
    from pack import labels, observation, observation_meshes
    from placement import Reject, propose
    from playback import LABELS, Replay
    from settle import settle

    a, cache, output, configuration = prepared
    groups, request_slot, candidates, context_slot, contexts = configuration
    catalog = groups[0]
    seed = a.seed + number
    stage = output if a.count == 1 else output / f"{seed:06d}"
    stage.mkdir()
    rejected = {}
    for retry in range(160):
        try:
            forced = {request_slot: candidates[retry % len(candidates)]} if a.target else {}
            if contexts:
                forced[context_slot] = contexts[retry % len(contexts)]
            s = propose(
                seed,
                retry,
                a.structure,
                library=groups,
                shape=a.container,
                objects=a.objects,
                packing=a.packing,
                forced=forced,
            )
            s, fall = settle(s, catalog=catalog, geometry_dir=ROOT / "assets/objects")
            break
        except Reject as error:
            reason = str(error)
            rejected[reason] = rejected.get(reason, 0) + 1
    else:
        raise RuntimeError(
            ("no settled layout for the requested combination in 160 proposals", rejected)
        )
    items = [catalog[i] for i in s["assets"]]
    bg = [i for i, x in enumerate(items) if x["oid"] == a.background]
    assert len(bg) == int(bool(a.background))
    s["targets"] = [i for i in range(s["n"]) if i not in bg]
    s["context_only"] = bg
    assert all(items[j]["role"] == "train" for j in s["targets"])
    if a.target:
        active = next(i for i, v in enumerate(items) if v["oid"] == a.target)
        s.update(focus=a.target, focus_instance=active)
    s.update(rejected=rejected, items=items, budget=a.budget, seed=seed)
    s.setdefault("birth", [0] * s["n"])
    np.save(stage / "fall.npy", fall)
    shapes = observation_meshes(s, items)
    observations = [observation(s, j, shapes) for j in range(s["n"])]
    np.savez(
        stage / "points.npz", **{k: np.stack([v[k] for v in observations]) for k in observations[0]}
    )
    if a.budget:
        sim = Replay(
            s, items, ROOT / "assets/objects", ROOT / "assets/sharpa/right_kp.xml", cache / "replay.so"
        )
        empty = (np.array([]), np.array([]), np.array([]), np.array([], dtype="i4"))
        pools = [empty if j in bg else control_pool(item) for j, item in enumerate(s["assets"])]
        results = [attempt(sim, j, pool, a.budget) for j, pool in enumerate(pools)]
        z = store_scene(seed, s, sim, pools, results, stage / "attempts.npz")
        assert set(z["target"]) == set(s["targets"]) == set(np.flatnonzero(z["offered"]))
        s["counts"] = summarize(z)
        s["grasp_control"] = z["grasp_control"]
        s["native_sha256"] = z["native_sha256"]
        s["status_names"] = LABELS
        good = (z["status"] == 0) & (z["axes"] == 500).all(1)
        positives = []
        for j in range(s["n"]):
            ix = np.where(good & (z["target"] == j))[0]
            if not len(ix):
                continue
            row = labels(s, j, z, ix, shapes[1][j])
            positives.append(dict(**row, attempt=ix, target=np.full(len(ix), j, dtype="i4")))
        if positives:
            np.savez(
                stage / "positives.npz",
                **{k: np.concatenate([v[k] for v in positives]) for k in positives[0]},
            )
    save(stage / "scene.json", s)

    return dict(
        seed=seed,
        folder=stage.name if a.count > 1 else ".",
        attempts_to_settle=retry + 1,
        counts=s.get("counts"),
    )


def main():
    global prepared
    p, a = arguments()
    start = time.monotonic()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent, prefix=".clutter-run-") as tmp:
        cache = Path(tmp)
        output = cache / "generated"
        os.environ.update(WORK=tmp, OUT=tmp, STAGE=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
        from common import save

        prepared = (a, cache, output, prepare(p, a))
        if a.budget:
            subprocess.run(
                ["bash", str(HERE / "build_native.sh"), sys.executable],
                env={**os.environ, "SRC": str(HERE)},
                check=True,
            )
            # Preload calibration before workers start. The native model is per scene.
            import pack

            if len(pack.HAND.lower) != 22:
                raise ValueError("hand calibration")
        workers = min(a.workers, a.count)
        if a.count > 1:
            output.mkdir()
        if workers > 1:
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
                summaries = list(pool.map(generate, range(a.count), chunksize=1))
        else:
            summaries = [generate(i) for i in range(a.count)]
        totals = Counter()
        for record in summaries:
            totals.update(record["counts"] or {})
        report = dict(
            out=str(a.out),
            container=NAMES[a.container],
            structure=a.structure,
            objects=a.objects,
            count=a.count,
            workers=workers,
            seed=a.seed,
            elapsed_s=round(time.monotonic() - start, 3),
            attempts_to_settle=sum(i["attempts_to_settle"] for i in summaries),
            counts=dict(totals) if a.budget else None,
        )
        if a.count > 1:
            save(output / "index.json", dict(**report, scenes=summaries))
        if a.out.exists() or a.out.is_symlink():
            raise FileExistsError(a.out)
        output.rename(a.out)
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
