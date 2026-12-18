"""Read one scene, inspect all targets, or re-execute one measured trial from the immutable release.
Usage: python code/inspect_scene.py 12008 --attempt 34 --replay
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from functools import lru_cache

import h5py
import numpy as np


@lru_cache(maxsize=2)
def catalog_at(root):
    return json.loads((root / "assets/catalog.json").read_bytes())


@lru_cache(maxsize=4)
def shard_lines(root, tag):
    return (root / "scenes" / (tag + ".jsonl")).read_bytes().splitlines()


class Scene:
    def __init__(self, root, sid):
        self.root = Path(root).resolve()
        self.meta = json.loads((self.root / "manifest.json").read_text())
        if sid < 0 or sid >= self.meta["scene_count"]:
            raise ValueError("scene out of range")
        self.sid = sid
        width = self.meta["scenes_per_shard"]
        block = sid // width
        if self.meta.get("partitions"):
            self.split = next(
                p["split"] for p in self.meta["partitions"] if p["start"] <= sid < p["end"]
            )
        else:
            self.split = "train" if sid < self.meta["train_scenes"] else "test"
        self.tag = f"{self.split}-{block:04d}"
        self.record = json.loads(shard_lines(self.root, self.tag)[sid % width])
        if self.record["id"] != sid:
            raise ValueError("scene manifest mismatch")
        assets = catalog_at(self.root)
        self.items = [dict(assets[str(k)]) for k in self.record["assets"]]
        self.targets = tuple(self.record.get("targets", range(len(self.items))))
        self.group = f"{sid:06d}"

    def spatial(self, j):
        """Return one measured top silhouette, support role, gaps and aggregate removal response."""
        if j < 0 or j >= len(self.items):
            raise IndexError(j)
        with h5py.File(self.root / "reports/spatial.h5", "r") as g:
            row = int(g["offset"][self.sid]) + j
            if int(g["scene_id"][row]) != self.sid or int(g["instance"][row]) != j:
                raise ValueError("spatial record mismatch")
            return {k: v[row] for k, v in g.items() if k != "offset"}

    def follow_twin(self, k):
        """Map a designated focus trial to the same source control in the other spatial condition."""
        if "twin" not in self.record:
            raise ValueError("this layout has no paired condition")
        with h5py.File(self.root / "rollouts" / (self.tag + ".h5"), "r") as g:
            u = g[self.group]
            if k < 0 or k >= len(u["target"]):
                raise IndexError(k)
            j = int(u["target"][k])
            src = int(u["source"][k])
            if j != self.record["focus_instance"]:
                raise ValueError("only the designated focus has matched trials")
            other = Scene(self.root, self.record["twin"])
            v = g[other.group]
            matches = np.flatnonzero((v["source"][:] == src) & (v["target"][:] == j))
            if len(matches) != 1:
                raise ValueError("paired control is not unique")
            return other, int(matches[0])

    def observation(self, j, environment_only=True):
        if not 0 <= j < len(self.items):
            raise IndexError(j)
        with h5py.File(self.root / "shards" / (self.tag + ".h5"), "r") as hf:
            o = hf["observations"]
            k = self.record["observation_begin"] + j
            raw = {name: ds[k] for name, ds in o.items()}
        if environment_only:
            raw["scene_points"] = raw["scene_points"][raw.pop("scene_mask") == 0][:1024].copy()
        return raw

    def attempt(self, k):
        with h5py.File(self.root / "rollouts" / (self.tag + ".h5"), "r") as h:
            z = h[self.group]
            if k < 0 or k >= len(z["target"]):
                raise IndexError(k)
            fields = (
                "target",
                "source",
                "pass_id",
                "ctrl",
                "entry",
                "lift",
                "status",
                "metrics",
                "axes",
                "strict",
                "quiet",
                "phase",
                "grasp_row",
            )
            a = {j: z[j][k] for j in fields}
            start, end = z["ptr"][k : k + 2]
            a["states"] = z["states"][start:end]
        return a

    def motion(self, kind="fall", target=0):
        if kind == "fall":
            with h5py.File(self.root / "rollouts" / (self.tag + ".h5"), "r") as h:
                return h[self.group + "/fall"][:]
        if kind == "remove":
            with h5py.File(self.root / "interventions" / (self.tag + ".h5"), "r") as h:
                return h[self.group + "/states"][target]
        raise ValueError("kind must be fall or remove")

    def check_drop(self):
        """Simulate the saved release schedule without the hand. Compare every 40 ms."""
        return replay_fall(self.root, self.record, self.items, self.motion("fall"))

    def replay(self, k, lib):
        from playback import Replay, recorded_closed

        a = self.attempt(k)
        sim = Replay(
            self.record,
            self.items,
            self.root / "assets/objects",
            self.root / "assets/sharpa/right_kp.xml",
            lib,
        )
        code, metrics, axes, phase, states = sim.execute(
            int(a["target"]), a["ctrl"], float(a["entry"]), float(a["lift"]),
            closed_loop=recorded_closed(a["phase"]),
        )
        if (
            code != a["status"]
            or not np.array_equal(axes, a["axes"])
            or not np.array_equal(phase, a["phase"])
        ):
            raise ValueError(
                ("replay decision changed", self.sid, k, code, axes, a["status"], a["axes"])
            )
        if states.shape != a["states"].shape or not np.allclose(
            states, a["states"], atol=2.0e-6, rtol=0.0
        ):
            raise ValueError(("rollout state mismatch", self.sid, k))
        if not np.allclose(metrics, a["metrics"], atol=2e-6, rtol=1.0e-5):
            raise ValueError("metrics mismatch")
        return float(np.max(np.abs(states - a["states"])))

    def summary(self):
        rec = self.record
        with h5py.File(self.root / "rollouts" / (self.tag + ".h5"), "r") as h:
            z = h[self.group]
            verified = z["strict"][:]
            target = z["target"][:]
            objects = [
                dict(
                    instance=j,
                    object_id=r["oid"],
                    scale=r["scale"],
                    official=r.get("official"),
                    tested=int((target == j).sum()),
                    role="target" if j in target else "context",
                    designated=rec.get("focus_instance") == j,
                    positive=np.flatnonzero((target == j) & verified).tolist(),
                )
                for j, r in enumerate(self.items)
            ]
            return dict(
                scene=self.sid,
                split=self.split,
                tag=self.tag,
                bin=rec["bin"],
                type=rec["requested"],
                release=rec["release_mode"],
                targets=list(self.targets),
                pair=rec.get("pair"),
                twin=rec.get("twin"),
                support=rec["physics"]["edges"],
                counts=rec["tally"],
                objects=objects,
            )


def replay_fall(root, record, items, trace):
    import mujoco as mj
    from world import assemble

    m, _ = assemble(items, record["bin"], root / "assets/objects")
    d = mj.MjData(m)
    birth = np.asarray(record.get("birth", [0] * len(items)))
    q = d.qpos.reshape(-1, 7)
    start = np.asarray(record["release"])
    q[:] = start
    mj.mj_forward(m, d)
    peak = 0.0
    for i, v in enumerate(trace):
        inactive = np.flatnonzero(birth > i)
        if len(inactive):
            q[inactive, :3] = [5.0, 0.0, -4.0]
            q[inactive, 0] += np.arange(len(inactive))
            d.qvel.reshape(-1, 6)[inactive] = 0
        entering = np.flatnonzero(birth == i)
        if len(entering):
            q[entering] = start[entering]
            d.qvel.reshape(-1, 6)[entering] = 0.0
            d.qacc_warmstart.reshape(-1, 6)[entering] = 0.0
            mj.mj_forward(m, d)
        active = birth <= i
        peak = max(peak, float(np.max(abs(v[active] - q[active]))))
        if i + 1 < len(trace):
            mj.mj_step(m, d, nstep=20)
    if peak > 2e-6 or d.warning.number.any():
        raise ValueError(("drop trajectory mismatch", record["id"], peak))
    return peak


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=int)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--attempt", type=int)
    p.add_argument("--replay", action="store_true")
    p.add_argument(
        "--check-drop", action="store_true", help="Check all recorded gravity-settling frames"
    )
    args = p.parse_args()
    s = Scene(args.root, args.scene)
    report = s.summary()
    if args.check_drop:
        report["drop_max_abs_error"] = s.check_drop()
    k = args.attempt
    if k is None and args.replay:
        k = next((o["positive"][0] for o in report["objects"] if o["positive"]), 0)
    if k is not None:
        a = s.attempt(k)
        report["attempt"] = dict(
            index=k,
            target=int(a["target"]),
            verified=bool(a["strict"]),
            status=int(a["status"]),
            axes=a["axes"].tolist(),
            frames=len(a["states"]),
            positive_table_row=int(a["grasp_row"]),
            training_label=s.split == "train" and bool(a["strict"]),
        )
        if s.record.get("focus_instance") == int(a["target"]) and "twin" in s.record:
            twin, index = s.follow_twin(k)
            report["matching_attempt"] = dict(
                scene=twin.sid, index=index, verified=bool(twin.attempt(index)["strict"])
            )
        if args.replay:
            src = Path(__file__).resolve().parent
            with tempfile.TemporaryDirectory(prefix="clutter-native-") as d:
                subprocess.run(
                    ["bash", str(src / "build_native.sh"), sys.executable],
                    check=True,
                    env={**os.environ, "WORK": d, "SRC": str(src)},
                )
                report["attempt"]["replay_max_abs_error"] = s.replay(k, Path(d) / "replay.so")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
