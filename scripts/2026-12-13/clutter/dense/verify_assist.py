"""Round-trip real production results through the portable CPU command and the project batch loader."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from common import read, save, sha
from dataset import NEW, link
from engine import W, J, V
import labels
from partitions import filename
from portable import bundle
from DexGrasp.data.hdf5 import ThreeStageDataset


def main():
    receipt = read(J / "receipts/early.json")
    labels.init()
    report = []
    with TemporaryDirectory(dir=W / "job") as scratch:
        root = Path(scratch)
        for name in ("shards", "splits", "scenes", "code", "assets/objects"):
            (root / name).mkdir(parents=True)
        bundle(root / "code", requirements=V / "code/requirements.txt")
        shutil.copyfile(Path(__file__).with_name("replay_delta.py"), root / "code/replay_delta.py")
        for folder in ("hand", "assets/sharpa"):
            for p in (NEW / folder).rglob("*"):
                if p.is_file():
                    link(p, root / p.relative_to(NEW))
        catalog = read(NEW / "assets/catalog.json")
        small = {}
        index = []
        for a in sorted({s // 50 * 50 for s in receipt["chunks"]})[:5]:
            tag = filename(a)
            data = labels.collect(a, [W / "reuse", W / "wave0"])
            if not np.any(data["source"] <= -2000000):
                continue
            link(NEW / "shards" / f"{tag}.h5", root / "shards" / f"{tag}.h5")
            link(NEW / "scenes" / f"{tag}.jsonl", root / "scenes" / f"{tag}.jsonl")
            n = len(data["ctrl"])
            result = labels.pack_delta(a, data, n, root / "shards")
            delta = f"delta-{tag}.h5"
            with h5py.File(root / "shards" / delta) as f:
                matches = f["grasps/source"][:] == b"Clutter-J2"
                assert matches.sum() == result["sources"]["Clutter-J2"]
                assert np.array_equal(matches, f["evidence/source"][:] <= -2000000)
                i = int(np.flatnonzero(matches)[0])
                sid = int(f["observations/scene_id"][int(f["grasps/observation_index"][i])][1:])
            scene = next(
                s
                for s in map(
                    json.loads, (root / "scenes" / f"{tag}.jsonl").read_text().splitlines()
                )
                if s["id"] == sid
            )
            for obj in scene["assets"]:
                record = catalog[str(obj)]
                small[str(obj)] = record
                file = f"assets/objects/{record['sha']}.npz"
                link(NEW / file, root / file)
            index += [
                dict(shard=f"shards/{tag}.h5", grasp_index=0),
                dict(shard=f"shards/{delta}", grasp_index=i),
            ]
        save(root / "assets/catalog.json", small)
        assert len(index) >= 4
        (root / "splits/train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index))
        clean = {
            k: v
            for k, v in os.environ.items()
            if k in ("HOME", "PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                     "PYTHONPATH", "PYTHONSAFEPATH", "PYTHONNOUSERSITE", "PYTHONDONTWRITEBYTECODE",
                     "LD_LIBRARY_PATH") or k.startswith("DEXGRASP_")
        }
        env = dict(clean, SRC=str(root / "code"), WORK=str(root))
        subprocess.run(
            ["bash", "code/build_native.sh", sys.executable], cwd=root, env=env, check=True
        )
        with TemporaryDirectory(dir=W / "job") as moved:
            new = Path(moved) / "package"
            root.rename(new)
            clean["PYTHONPATH"] = os.pathsep.join(filter(None, (str(new / "code"), clean.get("PYTHONPATH"))))
            for r in index[1::2]:
                command = [
                    sys.executable,
                    "-B",
                    "code/replay_delta.py",
                    Path(r["shard"]).name,
                    str(r["grasp_index"]),
                    "--library",
                    str(new / "replay.so"),
                ]
                one = json.loads(subprocess.check_output(command, cwd=new, env=clean))
                assert (
                    one["source"] == "Clutter-J2"
                    and one["success"]
                    and one["metrics_float32_match"]
                )
                report.append(one)
            ds = ThreeStageDataset(
                new,
                "train",
                0.2,
                training_only=True,
                batched_tensors=True,
                environment_only=True,
                condition_keys=("object_points", "scene_points", "grasp_direction_cmd", "h32"),
            )
            try:
                order = list(range(len(ds)))[::-1] + [1, 1, 0]
                b = ds.__getitems__(order)
                for i, k in enumerate(order):
                    one = ds[k]
                    for f, v in one["condition"].items():
                        np.testing.assert_allclose(
                            v.numpy(), b["condition"][f][i].numpy(), atol=1e-6
                        )
            finally:
                ds.close()
            save(
                J / "reports/replay-assist.json",
                dict(
                    sample_only=True,
                    reloaded=len(index),
                    replayed=report,
                    command="code/replay_delta.py",
                    native=sha(new / "replay.so"),
                ),
            )
            print(
                "verified", len(index), "training rows", len(report), "Clutter J2 six-axis replays"
            )


if __name__ == "__main__":
    main()
