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
    p.add_argument("--test", action="store_true")
    p.add_argument("--extra", help="Use the separate scene-directed recovery queue.")
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    assert len(a.gpus) == len(set(a.gpus)) and 64 % a.batch == 0
    verify_host("train")
    root = Path.cwd()
    run = OUT / "guard"
    guard_locks = root / ".local/experiments/gpu-locks"
    guard_locks.mkdir(exist_ok=True, parents=True)
    inputs = read(OUT / "receipts/clouds.json")
    assert sha(WORK / "clouds.npy") == inputs["sha"]
    worker = "clutter_extra_worker.py" if a.extra else "clutter_worker.py"
    requests = sha(WORK / "extra" / a.extra / "jobs.json") if a.extra else None
    code = [
        Path(__file__),
        Path(__file__).parent / "batched_ik.py",
        root / "DexGrasp/data/generation/jobs" / worker,
    ]
    ident = dict(
        inputs=inputs, code={i.name: sha(i) for i in code}, batch=a.batch, steps=20, seed=121300000
    )
    if a.extra:
        ident.update(requests=requests, seed=413000000, batch=8)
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
                extra=a.extra,
                requests=requests,
                gpu_uuid=uid,
                rank=rank,
                size=len(a.gpus),
                destination="fm-probe" if a.test else "fm",
                fingerprint=fingerprint,
                batch=a.batch,
                blocks=1 if a.test else (inputs["rows"] + 63) // 64,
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
