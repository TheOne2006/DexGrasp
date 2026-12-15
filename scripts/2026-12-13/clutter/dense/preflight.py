"""Test all input shards and a temporary set of supplemental rows. Do not publish anything."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter

from common import read, save
import labels
import release_dense as release
from engine import J, W
from dataset import NEW
from partitions import filename
from replay_delta import replay


def trial():
    labels.init()
    with TemporaryDirectory(dir=W / "job") as scratch:
        root = Path(scratch)
        release.W = root
        release.NEW = root
        for name in ("hand", "scenes", "assets", "reports"):
            (root / name).symlink_to(NEW / name, target_is_directory=True)
        for name in ("base-parts", "experimental", "train_ids"):
            (root / f"{name}.json").symlink_to(W / f"{name}.json")
        (root / "splits").mkdir()
        (root / "shards").mkdir()
        tally = read(W / "base-parts.json")
        deltas = {k: dict(rows=0) for k in tally if k.startswith("train-")}
        for tag in tally:
            f = f"{tag}.h5"
            (root / "shards" / f).hardlink_to(NEW / "shards" / f)
        count = sum(tally[k] for k in deltas)
        diagnostic = J / "reports/integration"
        examples = []
        for a in sorted({j // 50 * 50 for j in read(diagnostic / "manifest.json")["selected"]}):
            chunk = labels.collect(a, [W / "reuse", diagnostic])
            tag = filename(a)
            n = len(chunk["ctrl"])
            if not n:
                continue
            deltas[tag] = labels.pack_delta(a, chunk, n, root / "shards")
            count += n
            for i in (0, n // 2, n - 1):
                r = replay(root, f"delta-{tag}.h5", i, W / "replay.so")
                assert r["success"] and r["metrics_float32_match"], r
                examples.append(r)
        save(root / "delta-parts.json", deltas)
        print("physics", len(examples), Counter(r["source"] for r in examples), flush=True)
        report = release.verify_data(count)
        print("verified", report, flush=True)
        release.indexes()
        result = release.smoke(root, count)
        print("verified batch and single readers", result, flush=True)
        save(
            J / "reports/preflight.json",
            dict(excluded=True, checks=report, readers=result, replay=examples),
        )


if __name__ == "__main__":
    trial()
