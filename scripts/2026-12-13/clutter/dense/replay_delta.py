"""Read one augmented training row and reproduce the original six stress tests from the portable package."""

import argparse
import json
from pathlib import Path
from functools import lru_cache

import h5py
import numpy as np
from playback import METRICS, STRESS, Replay
from world import controllers


@lru_cache(1)
def catalog(root):
    return json.loads((root / "assets/catalog.json").read_bytes())


def replay(root, shard, index, library):
    if (
        not shard.startswith("delta-train-")
        or Path(shard).name != shard
        or not shard.endswith(".h5")
    ):
        raise ValueError("Use a delta-train-XXXX.h5 filename")
    with h5py.File(root / "shards" / shard, "r") as h:
        policy = h.attrs.get("grasp_control", "open")
        if policy not in ("closed", "open"):
            raise ValueError(f"Unknown recorded control policy {policy}")
        g = h["grasps"]
        e = h["evidence"]
        if not 0 <= index < len(g["candidate_id"]):
            raise IndexError(index)
        obs = int(g["observation_index"][index])
        o = h["observations"]
        sid = int(o["scene_id"][obs][1:])
        slot = int(o["instance"][obs])
        label = g["candidate_id"][index].decode()
        source = g["source"][index].decode()
        oid = o["object_id"][obs].decode()
        ctrl = np.column_stack((g["t"][index], e["wrist_quat"][index], g["q"][index]))
        distance, lift = float(e["entry"][index]), float(e["lift"][index])
        expected = e["metrics"][index]
        quiet = bool(g["quiet"][index])
    scenes = root / "scenes" / (shard[6:-3] + ".jsonl")
    scene = next(s for s in map(json.loads, scenes.read_text().splitlines()) if s["id"] == sid)
    assets = [catalog(root)[str(k)] for k in scene["assets"]]
    assert assets[slot]["oid"] == oid and scene["observation_begin"] + slot == obs
    sim = Replay(
        scene, assets, root / "assets/objects", root / "assets/sharpa/right_kp.xml", library
    )
    code, metrics, axes, _, _ = sim.execute(
        slot, controllers(ctrl, sim.obj[slot]), distance, lift, closed_loop=policy == "closed"
    )
    exact = np.array_equal(metrics.astype("f4"), expected)
    passed = (
        code == 0
        and np.all(axes == STRESS)
        and bool(metrics[6] <= 0.020 and metrics[7] <= 15) == quiet
    )
    return dict(
        candidate=label,
        grasp_control=policy,
        native_sha256=sim.lib.fingerprint,
        source=source,
        object_id=oid,
        success=bool(passed),
        axes=axes.tolist(),
        metrics_float32_match=bool(exact),
        metrics=dict(zip(METRICS, metrics.tolist())),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard")
    p.add_argument("index", type=int)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = p.parse_args()
    result = replay(args.root.resolve(), args.shard, args.index, args.library.resolve())
    print(json.dumps(result, indent=2))
    if not result["success"]:
        raise SystemExit(1)
