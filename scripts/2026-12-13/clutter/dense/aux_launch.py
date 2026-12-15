"""Only use the assigned Kingsoft Dev devices through the project production guard."""

from pathlib import Path
import os, sys, subprocess, json, hashlib
from common import read, save, sha, verify_host

if __name__ == "__main__":
    name, mode, gpu = sys.argv[1:4]
    i = int(gpu)
    assert mode in ("adapt", "compare", "propose", "extra0", "extra1")
    uid = verify_host("dev")["gpu_uuids"][i]
    gpu_info = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu,
            "--query-gpu=uuid,name,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    assert (
        gpu_info.split(",")[0] == uid and "5090" in gpu_info and int(gpu_info.split(",")[-1]) < 150
    )
    O = Path(os.environ["AUX"])
    root = Path.cwd()
    (O / "guard" / uid).mkdir(exist_ok=True, parents=True)
    (O / "guard/cache/torch/kernels").mkdir(exist_ok=True, parents=True)
    locks = [
        root / ".local/experiments/gpu-locks" / (uid + ".lock"),
        O / "guard" / uid / "guard.lock",
        O / "guard" / uid / "execution.lock",
    ]
    for p in locks:
        p.touch(exist_ok=True)
    worker = "clutter_assist_worker.py"
    ckpt = Path(os.environ["MODELS"]) / "step_000000.pt"
    params = dict(
        source=str(root),
        python=sys.executable,
        output_root=str((O / "guard").resolve()),
        worker=worker,
        role=mode,
        gpu_uuid=uid,
        locks=list(map(str, locks)),
        cpu_ids=sorted(os.sched_getaffinity(0))[i * 3 : i * 3 + 3],
        blas_threads=1,
        capture_qp=False,
        cache_aware_memory=True,
        archive_runtime=False,
        training=sha(O / "training-index.json"),
        source_weight_sha256=sha(ckpt),
        start_checkpoint=str(ckpt),
        seed=42,
        batch=int(os.environ.get("AUX_BATCH", "128")),
        steps=5000,
        warmup=250,
        lr=0.00012,
        lr_end=0.000012,
        comparison="fixed independent holdout from internal only, equal initial noise 12 samples x 384 targets, 20 Euler steps, identical constrained IK, all admitted replayed",
        algorithm="scene residual only, joint object/environment encoder frozen, direct point-cloud-only three-stage flow matching",
        execution_code=sha(root / "DexGrasp/data/generation/jobs" / worker),
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    f = O / "guard" / uid / (name + ".json")
    if f.exists():
        raise FileExistsError(f)
    save(f, params)
    sys.exit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "DexGrasp.data.generation.jobs.run",
                str(f.resolve()),
                "--name",
                name,
            ]
        )
    )
