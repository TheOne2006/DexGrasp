"""Matched-noise internal benchmark and production proposals for hard slots."""

import os, hashlib, time
from pathlib import Path
from common import read, save, arrays, sha, CKPT
from engine import J, W, V
import torch, numpy as np
from DexGrasp.inference.predict import predict
from DexGrasp.models.checkpoint import load_model
from batched_ik import SharpaIK

O = J / "aux"


def run(cfg):
    compare = cfg["role"] == "compare"
    followup = cfg["role"] in ("extra0", "extra1")
    split = "internal" if compare else "extra" if followup else "train"
    root = W / f"aid-{split}"
    selection = read(O / (split + "-selection.json"))
    assert (
        sha(root.with_suffix(".json")) == selection["slots"]
        and sha(root.with_suffix(".npy")) == selection["clouds"]
    )
    slots = read(root.with_suffix(".json"))
    clouds = np.load(root.with_suffix(".npy"))
    assert len(slots) == len(clouds) == selection["targets"]
    out = O / "benchmark" if compare else W / ("aid-extra" if followup else "aid")
    out.mkdir(exist_ok=True)
    models = Path(os.environ["MODELS"])
    trained = read(O / "step_005000.json")
    assert (
        read(O / "trained.json")["steps"] == 5000
        and read(O / "guard/runs/assist-a/result.json")["status"] == "PASS"
    )
    if not compare:
        decision = read(O / "decision.json")
        assert decision["enable"] and decision["trained"] == trained["sha256"]
    on = torch.device("cuda:0")
    ik = SharpaIK(V / "hand/hand_spec.json", on)
    report = {"ik": ik.check(), "split": split, "input": selection, "models": {}}
    phases = (
        [
            ("floating", CKPT),
            ("unadapted", models / "step_000000.pt"),
            ("clutter", models / trained["path"]),
        ]
        if compare
        else [("clutter", models / trained["path"])]
    )
    for label, checkpoint in phases:
        digest = sha(checkpoint)
        assert (
            digest
            == {
                "floating": read(J / "receipts/clouds.json")["weights"],
                "unadapted": cfg["source_weight_sha256"],
                "clutter": trained["sha256"],
            }[label]
        )
        model, state = load_model(checkpoint, on)
        assert model.cfg.use_scene == (label != "floating") and model.cfg.optional_grasp_conditions
        if label == "clutter":
            assert state["data_identity"]["index_sha256"] == cfg["training"]
        del state
        n = 12 if compare else 16
        batch = 48 if compare else 128
        start = time.monotonic()
        accepted = 0
        cut = 460 * 128
        begin, limit = (
            ((0, cut) if cfg["role"] == "extra0" else (cut, len(clouds)))
            if followup
            else (0, len(clouds))
        )
        for a in range(begin, limit, batch):
            end = min(a + batch, len(clouds))
            dest = out / f"{label}-{a:05d}.npz"
            seed = (210300000 if compare else 320300000 if followup else 310300000) + a
            torch.manual_seed(seed)
            noise = torch.randn((end - a) * n, *model.cfg.state_shape, device=on)
            noise_sha = hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest()
            if dest.exists():
                with np.load(dest) as current:
                    assert (
                        current["model"].item() == digest and current["noise"].item() == noise_sha
                    )
                    accepted += len(current["source"])
                continue
            raw = {"object_points": clouds[a:end, 0]}
            if model.cfg.use_scene:
                raw["scene_points"] = clouds[a:end, 1]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred = predict(model, raw, candidates=n, steps=20, noise=noise)
            c, fit, diag = ik.solve(pred)
            assert np.isfinite(c).all() and np.isfinite(diag).all() and np.isfinite(fit).all()
            mask = (diag[:, :, 0].max(1) <= 0.003) & (diag[:, :, 2].max(1) <= 0.003)
            which = np.flatnonzero(mask)
            counts = mask.reshape(-1, n).sum(1)
            arrays(
                dest,
                model=digest,
                noise=noise_sha,
                step=a,
                ctrl=c[mask],
                error=diag[mask, :, 0].max(1),
                source=(which % n).astype("i2"),
                offset=np.r_[0, counts.cumsum()].astype("i4"),
            )
            accepted += len(which)
            print(
                label, end, accepted, "/", end * n, round(time.monotonic() - start, 2), flush=True
            )
        report["models"][label] = dict(
            checkpoint=digest, eligible=accepted, generated=(limit - begin) * n
        )
        del model
        torch.cuda.empty_cache()
    save(
        O
        / (
            "comparison-gpu.json"
            if compare
            else cfg["role"] + "-candidates.json"
            if followup
            else "assist-candidates.json"
        ),
        report,
    )
