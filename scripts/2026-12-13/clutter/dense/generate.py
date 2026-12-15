"""Allocate verified idle Kingsoft Train devices and checkpoint per 64 asset scales."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import OUT, WORK, read, save, sha, verify_host


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--wave", type=int, default=0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    assert len(a.gpus) == len(set(a.gpus)) and 64 % a.batch == 0
    verify_host("train")
    root = Path.cwd()
    run = OUT / "guard"
    guard_locks = root / ".local/experiments/gpu-locks"
    guard_locks.mkdir(exist_ok=True, parents=True)
    inputs = read(OUT / "receipts/clouds.json")
    assert sha(WORK / "clouds.npy") == inputs["sha"]
    worker = "clutter_dense_worker.py"
    count = (inputs["rows"] + 31) // 32
    expect = {
        "worker": sha(root / "DexGrasp/data/generation/jobs" / worker),
        "ik": sha(Path(os.environ["SRC"]) / "batched_ik.py"),
        "inputs": inputs,
        "batch": a.batch,
        "seed": 510030000 + a.wave * 1000000,
        "wave": a.wave,
        "free": 320,
        "conditioned": 192,
    }
    ident = expect
    fingerprint = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
    save(OUT / "receipts" / f"{a.name}.json", dict(fingerprint=fingerprint, **ident))
    gpus = list(csv.reader((OUT / "receipts/train.csv").read_text().splitlines()))[1:]
    cpus = sorted(os.sched_getaffinity(0))
    configs = []
    for rank, idx in enumerate(a.gpus):
        uid = gpus[idx][1].strip()
        actual = subprocess.check_output(
            ["nvidia-smi", "-i", str(idx), "--query-gpu=uuid", "--format=csv,noheader"], text=True
        ).strip()
        assert uid == actual
        dst = run / uid
        dst.mkdir(parents=True, exist_ok=True)
        f = dst / (a.name + ".json")
        if f.exists():
            raise FileExistsError(f)
        locks = [guard_locks / (uid + ".lock"), dst / "guard.lock", dst / "execution.lock"]
        for path in locks:
            path.touch(exist_ok=True)
        save(
            f,
            dict(
                source=str(root),
                python=sys.executable,
                output_root=str(run.resolve()),
                worker=worker,
                wave=a.wave,
                gpu_uuid=uid,
                rank=rank,
                size=len(a.gpus),
                destination=f"bank-{a.wave}",
                fingerprint=fingerprint,
                batch=a.batch,
                blocks=min(a.limit, count) if a.limit else count,
                locks=list(map(str, locks)),
                cpu_ids=cpus[rank * 4 : rank * 4 + 4],
                blas_threads=1,
                capture_qp=False,
                cache_aware_memory=True,
                archive_runtime=False,
            ),
        )
        configs.append(
            [
                sys.executable,
                "-m",
                "DexGrasp.data.generation.jobs.run",
                str(f.resolve()),
                "--name",
                a.name + "-" + str(idx),
            ]
        )
    with ThreadPoolExecutor(len(configs)) as executor:
        results = list(executor.map(subprocess.call, configs))
    print("guard exit", results)
    if any(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
