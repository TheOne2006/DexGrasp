"""Run the unchanged DexGrasp training audit, either in staging or after publication."""

import sys
import time
from pathlib import Path

from common import OFFICIAL, read, save

from DexGrasp.data.audit_receipt import (
    auditor_sources,
    create_receipt,
    verified_identity,
)


def validate(root, create):
    p = root / "reports/training-audit.json"
    opts = dict(dataset_format="data_v2", official_test_root=OFFICIAL)
    before = auditor_sources()
    t = time.monotonic()
    if create:
        print(
            "Starting unmodified project audit",
            time.time(),
            sum(1 for p in (root / "shards").glob("*.h5")),
            flush=True,
        )
        receipt = create_receipt(root, 0.2, **opts)
        if before != receipt["auditor_sources"]:
            raise RuntimeError("source revision changed during audit")
        save(p, receipt)
        print("content audit complete", time.monotonic() - t, flush=True)
    ident = verified_identity(root, 0.2, p, **opts)
    m = read(root / "manifest.json")
    totals = {k: m[k]["positive"] for k in ("train", "test")}
    assert (
        ident["samples"] == totals
        and ident["deep"]
        and len(ident["shard_stats"]) == m.get("indexed_shard_count", m["shard_count"])
    )
    print(
        "Verified",
        ident["samples"],
        "scene IDs with positives",
        ident["scenes"],
        "objects",
        ident["objects"],
        "shards",
        len(ident["shard_stats"]),
        "wall time",
        time.monotonic() - t,
        flush=True,
    )


if __name__ == "__main__":
    validate(Path(sys.argv[1]), "--create" in sys.argv[2:])
