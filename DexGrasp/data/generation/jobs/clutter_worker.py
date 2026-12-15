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
    from scipy.spatial.transform import Rotation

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
    out = WORK / config["destination"]
    out.mkdir(exist_ok=True)
    batch = config["batch"]
    start = time.monotonic()
    done = 0
    valid = 0
    total = 0
    for step in range(config["rank"], config["blocks"], config["size"]):
        first = step * 64
        last = min(first + 64, len(cloud))
        destination = out / f"{step:04d}.npz"
        if destination.is_file():
            with np.load(destination) as z:
                if z["fingerprint"].item() != config["fingerprint"] or z["ctrl"].shape != (
                    last - first,
                    96,
                    3,
                    29,
                ):
                    raise ValueError("incompatible cached predictions")
            continue
        pack = []
        for i in range(first, last, batch):
            m = min(i + batch, last)
            points = torch.as_tensor(cloud[i:m].copy(), device=device)
            seed = 121300000 + i
            torch.manual_seed(seed)
            # 64 unconditional and 8x4 wrist-directed samples. No reference palm distance.
            dirs = torch.nn.functional.normalize(torch.randn(len(points) * 8, 3, device=device), dim=1)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                a = predict(model, dict(object_points=points), candidates=64, steps=20)
                b = predict(
                    model,
                    dict(object_points=points.repeat_interleave(8, 0), grasp_direction_cmd=dirs),
                    candidates=4,
                    steps=20,
                )
            samples = torch.cat((a, b.reshape(len(points), 32, 3, 21, 3)), dim=1).float()
            ctrl, fit, diag = ik.solve(samples)
            assert np.isfinite(ctrl).all() and np.isfinite(diag).all()
            pack.append(
                dict(
                    ctrl=ctrl.reshape(len(points), 96, 3, 29),
                    fit=fit.reshape(len(points), 96, 3, 21, 3),
                    diag=diag.reshape(len(points), 96, 3, 3),
                    direction=dirs.cpu().numpy().reshape(len(points), 8, 3),
                )
            )
            if not done and i == first:
                for ri in range(3):
                    x = ctrl[ri, 1]
                    ref = ik.hand.world_keypoints(
                        Rotation.from_quat(x[3:7], scalar_first=True).as_matrix()
                        @ np.array(ik.hand.spec["official_from_grasp_rotation"]),
                        x[:3],
                        x[7:],
                    )
                    assert np.max(abs(ref - fit[ri, 1])) < 2e-6
                print(
                    "FK check",
                    check,
                    "shape",
                    tuple(samples.shape),
                    "mm",
                    np.percentile(diag[:, :, 0] * 1000, [10, 50, 90, 99]),
                    flush=True,
                )
        data = {k: np.concatenate([v[k] for v in pack], axis=0) for k in pack[0]}
        mask = (data["diag"][:, :, :, 0].max(2) <= 0.003) & (data["diag"][:, :, :, 2].max(2) <= 0.003)
        arrays(destination, **data, mask=mask, fingerprint=config["fingerprint"], offset=first)
        done += 1
        valid += int(mask.sum())
        total += mask.size
        print(
            step,
            first,
            last,
            "valid",
            valid,
            "of",
            total,
            "candidates/s",
            round(total / (time.monotonic() - start), 1),
            flush=True,
        )
    save(
        receipt / "fm.json",
        dict(
            fk=check,
            elapsed=time.monotonic() - start,
            accepted=valid,
            candidates=total,
            blocks=done,
            peak_bytes=torch.cuda.max_memory_allocated(),
            weights=provenance["weights"],
        ),
    )


if __name__ == "__main__":
    main()
