"""Exercise both DexGrasp dataset interfaces and a real, no-gradient Tabletop J2 pass."""

import sys
from pathlib import Path

import torch
from common import OUT, TEAM, read, save, sha
from torch.utils.data import DataLoader

from DexGrasp.data.hdf5 import ThreeStageDataset
from DexGrasp.inference.predict import predict
from DexGrasp.models.checkpoint import load_model


def exercise(base, forward=True):
    report = []
    scale = 0.2
    torch.set_num_threads(2)
    torch.manual_seed(1312)
    for split in ("train", "test"):
        conditions = ("object_points", "scene_points", "grasp_direction_cmd", "h32")
        legacy = ThreeStageDataset(base, split, scale, condition_keys=conditions + ("scene_mask",))
        new = ThreeStageDataset(base, split, scale, condition_keys=conditions, environment_only=True)
        batched = ThreeStageDataset(
            base,
            split,
            scale,
            training_only=True,
            condition_keys=conditions,
            environment_only=True,
            batched_tensors=True,
        )
        assert len(new) == read(base / "manifest.json")[split]["positive"]
        ids = [0, 1, len(new) // 3, len(new) - 2, len(new) - 1, 0]
        sample = next(
            iter(
                DataLoader(
                    batched, batch_size=len(ids), sampler=ids, num_workers=0, collate_fn=lambda x: x
                )
            )
        )
        if isinstance(sample, list):
            sample = torch.utils.data.default_collate(sample)
        assert tuple(sample["keypoints_gt"].shape) == (len(ids), 3, 21, 3)
        for j, i in enumerate(ids):
            q = new[i]
            a = legacy[i]
            rows = a["condition"]["scene_points"][a["condition"]["scene_mask"] == 0][:1024]
            assert torch.allclose(q["condition"]["scene_points"], rows)
            for k in conditions:
                assert torch.allclose(sample["condition"][k][j], q["condition"][k], atol=2e-6)
            assert torch.allclose(sample["keypoints_gt"][j], q["keypoints_gt"], atol=2e-6)
        raw, _ = legacy.raw(0)
        report.append(
            dict(
                split=split,
                count=len(new),
                indices=ids,
                shape={k: list(v.shape) for k, v in sample["condition"].items()},
                keypoints=list(sample["keypoints_gt"].shape),
            )
        )
        print(report[-1], flush=True)
        legacy.close()
        new.close()
        batched.close()
    out = dict(readers=report)
    if forward:
        w = TEAM.parent / "checkpoints/2026-12-12/tabletop_j2_270k_init/step_000000.pt"
        model, state = load_model(w, "cpu")
        assert model.cfg.optional_environment and model.cfg.use_scene
        x = {
            "object_points": raw["object_points"][None],
            "scene_points": raw["scene_points"][raw["scene_mask"] == 0][:1024][None],
        }
        with torch.no_grad():
            pred = predict(model, x, candidates=2, steps=3)
        assert tuple(pred.shape) == (1, 2, 3, 21, 3) and bool(torch.isfinite(pred).all())
        out["forward"] = dict(
            model=w.parent.name,
            step=0,
            sha256=sha(w),
            shape=list(pred.shape),
            steps=3,
            description="inference interface only, no training or performance claim",
        )
        print(out["forward"], flush=True)
    save(OUT / "receipts" / ("reader-v2.json" if forward else "reader-published-v2.json"), out)


if __name__ == "__main__":
    exercise(Path(sys.argv[1]), "--no-forward" not in sys.argv)
