"""Isolated end-to-end compatibility proof. Outputs are temporary and never counted."""

import tempfile, os, shutil, sys, json
from pathlib import Path
import numpy as np, h5py
from common import save, read
from engine import W, J, V
from dataset import NEW, link
from partitions import filename
import labels
from DexGrasp.data.hdf5 import ThreeStageDataset
from DexGrasp.data.audit import audit_dataset
from common import OFFICIAL


def test():
    labels.init()
    with tempfile.TemporaryDirectory(dir=W / "job") as d:
        r = Path(d)
        (r / "shards").mkdir()
        (r / "splits").mkdir()
        shutil.copytree(NEW / "hand", r / "hand")
        groups = read(J / "reports/integration/manifest.json")["selected"]
        written = {}
        train = []
        for a in sorted({s // 50 * 50 for s in groups})[:3]:
            name = filename(a)
            link(NEW / "shards" / (name + ".h5"), r / "shards" / (name + ".h5"))
            data = labels.collect(a, [W / "reuse", J / "reports/integration"])
            n = min(160, len(data["ctrl"]))
            result = labels.pack_delta(a, {k: v[:n] for k, v in data.items()}, n, r / "shards")
            written[name] = result
            train.append((name, 5))
            train.append(("delta-" + name, n))
        link(NEW / "shards/test-1157.h5", r / "shards/test-1157.h5")
        for split, tags in [("train", train), ("test", [("test-1157", 3)])]:
            with (r / "splits" / (split + ".jsonl")).open("w") as f:
                for name, n in tags:
                    for k in range(n):
                        f.write(
                            json.dumps(dict(shard="shards/" + name + ".h5", grasp_index=k)) + "\n"
                        )
        proof = audit_dataset(
            r, 0.2, deep=True, dataset_format="data_v2", official_test_root=OFFICIAL
        )
        for mode in [True, False]:
            keys = ("object_points", "scene_points", "grasp_direction_cmd", "h32") + (
                () if mode else ("scene_mask",)
            )
            ds = ThreeStageDataset(r, "train", 0.2, condition_keys=keys, environment_only=mode)
            for i in [0, 5, 100, -2 % len(ds), 0]:
                assert ds[i]["condition"]["scene_points"].shape == (1024 if mode else 2048, 3)
            ds.close()
        print("independent loader test", proof["samples"], flush=True)
        save(
            J / "reports/storage-test.json",
            dict(verified=proof["samples"], shards=written, excluded=True),
        )


if __name__ == "__main__":
    test()
