"""Run only via the standard project GPU guard. Clutter views share object-frame candidates."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    me = json.loads(Path(os.environ["DEXONOMY_PID_RECEIPT"]).read_text())
    if me["status"] != "PASS" or me["local_pid"] != os.getpid() or me["gpu_uuid"] != config["gpu_uuid"]:
        raise RuntimeError("GPU guard receipt required")
    import torch
    from batched_ik import SharpaIK
    from common import CKPT, TT, WORK, arrays, read, save, sha

    from DexGrasp.inference.predict import predict
    from DexGrasp.models.checkpoint import load_model

    assert torch.cuda.device_count() == 1 and "5090" in torch.cuda.get_device_name(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    receipt = Path(os.environ["DEXONOMY_PID_RECEIPT"]).parent
    provenance = read(Path(os.environ["OUT"]) / "receipts/clouds.json")
    assert sha(CKPT) == provenance["weights"]
    assert sha(WORK / "bank.json") == provenance["index_sha"]
    cloud = np.load(WORK / "clouds.npy", mmap_mode="r")
    device = torch.device("cuda:0")
    model, state = load_model(CKPT, device)
    print(
        "checkpoint",
        CKPT.name,
        state.get("step"),
        state.get("method"),
        model.cfg.condition_keys,
        flush=True,
    )
    assert model.cfg.optional_grasp_conditions and not model.cfg.use_scene and model.method == "fm"
    del state
    ik = SharpaIK(TT / "hand/hand_spec.json", device)
    check = ik.check()
    base = WORK / "extra" / config["extra"]
    assert sha(base / "jobs.json") == config["requests"]
    jobs = read(base / "jobs.json")
    start = time.monotonic()
    admitted = 0
    total = 0
    for k in range(config["rank"], (len(jobs) + 7) // 8, config["size"]):
        dst = base / f"{k:05d}.npz"
        if dst.exists():
            with np.load(dst) as z:
                if z["fingerprint"].item() != config["fingerprint"]:
                    raise ValueError("rescue identity mismatch")
            continue
        batch = jobs[k * 8 : k * 8 + 8]
        points = torch.tensor(
            np.array([cloud[r["asset"]] for r in batch]), dtype=torch.float32, device=device
        )
        dirs = torch.tensor([r["directions"] for r in batch], device=device, dtype=torch.float32)
        dirs = dirs.reshape(-1, 3)
        seed = 413000000 + batch[0]["scene"] * 100 + batch[0]["target"]
        torch.manual_seed(seed)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = predict(
                model,
                dict(object_points=points.repeat_interleave(12, 0), grasp_direction_cmd=dirs),
                candidates=16,
                steps=20,
            )
        ctrl, fit, diag = ik.solve(pred)
        n = len(batch)
        mask = (diag[:, :, 0].max(1) <= 0.003) & (diag[:, :, 2].max(1) <= 0.003)
        assert np.isfinite(ctrl).all() and np.isfinite(fit).all()
        arrays(
            dst,
            fingerprint=config["fingerprint"],
            ctrl=ctrl.reshape(n, 192, 3, 29),
            fit=fit.reshape(n, 192, 3, 21, 3),
            mask=mask.reshape(n, 192),
            diag=diag.reshape(n, 192, 3, 3),
            seed=seed,
        )
        total += mask.size
        admitted += int(mask.sum())
        print(k, len(batch), admitted, total, round(time.monotonic() - start, 1), flush=True)
    save(
        receipt / "fm.json",
        dict(
            accepted=admitted,
            candidates=total,
            elapsed=time.monotonic() - start,
            fk=check,
            weights=provenance["weights"],
            requests=config["requests"],
        ),
    )


if __name__ == "__main__":
    main()
