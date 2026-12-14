"""Select T2 candidates before contact projection. Physics always consumes sealed choices."""
import json
import os
import tempfile
import time
from pathlib import Path
from contextlib import ExitStack, closing

import numpy as np
import torch

from DexGrasp.artifacts import sha256
from DexGrasp.data.generation.floating.recovery import isolate_batches, simulation_fault
from DexGrasp.data.generation.floating.sampling import seed_for
from DexGrasp.data.generation.floating.worker import clear_device
from DexGrasp.evaluation.tiny_gpu import solve_candidate
from DexGrasp.inference.predict import predict
from DexGrasp.models.tabletop_selector import select_five
from .records import allocation, encode, pose_lock

POLICY = "tabletop-top1-of-five/v1"


def expand(slots):
    candidates = []
    for slot in slots:
        prefix, suffix = slot["id"].rsplit("/", 1)
        if suffix != "c0000" or slot["noise_seed"] != seed_for(42, slot["id"], "noise"):
            raise ValueError("Expected the original v800 direction allocation")
        for c in range(5):
            uid = f"{prefix}/c{c:04d}"
            candidates.append(dict(id=uid, direction=slot["direction"], noise_seed=seed_for(42, uid, "noise")))
    return candidates


def classify(exc):
    return {"message": str(exc)} if isinstance(exc, FloatingPointError) else simulation_fault(exc)


def generate(model, cloud, data, limit, on_keys=None, batches=None):
    device = next(model.parameters()).device.type
    reset = clear_device if device == "cuda" else lambda: None
    count = len(data["id"])
    noise = torch.stack([torch.randn((3, 21, 3), generator=torch.Generator().manual_seed(int(s)))
                         for s in data["noise_seed"]])
    data["noise"] = noise.numpy()
    reasons = {}

    def execute(indices, choices):
        start = time.monotonic()
        cond = {k: np.repeat(v[None], len(indices), axis=0) for k, v in cloud.items()}
        cond["grasp_direction_cmd"] = data["direction"][indices]
        noise_ids = (np.asarray(indices)[:, None] + np.arange(choices)).reshape(-1)
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            out = predict(model, cond, steps=20, candidates=choices, noise=noise[noise_ids])
        keys = out.reshape(len(noise_ids), 3, 21, 3).float().cpu().numpy()
        if batches is not None:
            batches.append((len(noise_ids), start, time.monotonic()))
        return keys

    def save_group(first, keys):
        indices = (np.asarray(first)[:, None] + np.arange(5)).reshape(-1)
        data["keypoints"][indices] = keys
        if on_keys is not None:
            on_keys(indices)

    def individual(indices):
        def save(ix, keys):
            data["keypoints"][ix] = keys
            if on_keys is not None:
                on_keys(np.asarray(ix))
        def failed(i, why):
            reasons[str(i)] = why["message"]
        isolate_batches(indices, limit, lambda ix: execute(ix, 1), classify, reset, save, failed)

    if limit < 1:
        raise ValueError("Generation capacity must be positive")
    if limit < 5:
        individual(list(range(count)))
    else:
        # Keep the native cap in generated candidates, sharing the encoder across each five.
        isolate_batches(list(range(0, count, 5)), limit // 5, lambda ix: execute(ix, 5),
                        classify, reset, save_group, lambda i, _: individual(list(range(i, i + 5))))
    return reasons


def score_pose(selector, cloud, data, pose, order, hand):
    """Encode once in the normal path. Isolate a numerical failure or allocation error."""
    n = len(data["id"])
    fields = {"fk": (21, 3), "wrist": (3,), "logit": (), "score": ()}
    output = {k: np.full((n, *shape), np.nan, np.float32) for k, shape in fields.items()}
    output["valid"] = np.zeros(n, bool)
    errors = {}
    controls = data["direct_controls"]
    if "ik_frame_attempted" in data:
        controls = controls[:, 1]
    def execute(ix):
        return selector.score(cloud, controls[ix], pose, order, hand, data["ik_valid"][ix])
    def save(ix, answer):
        for k in output:
            output[k][ix] = answer[k]
    def failed(i, diagnostic):
        errors[str(i)] = diagnostic["message"]
    reset = clear_device if selector.device.type == "cuda" else lambda: None
    isolate_batches(list(range(n)), n, execute, classify, reset, save, failed)
    return dict(output, scoring_errors=np.array(encode(errors)))


def build_pose(runtime, path, raw, slots, cloud, limit):
    from .pipeline import joint_layout
    from DexGrasp.envs.dexonomy.stages.gen_grasp_warp_resident import _make_refinement_host
    host = _make_refinement_host(runtime.refine_config, path, mixed=True)
    names, order = joint_layout(runtime.hand, host)
    del host
    pose = np.asarray(raw["scene"][raw["task"]["obj_name"]]["pose"])
    attempts = expand(slots)
    data, _ = allocation(attempts)
    del data["projected_grasp"], data["refined_controls"]
    start = time.monotonic()
    reasons = generate(runtime.model, cloud, data, limit)
    generated = time.monotonic()
    data["generation_valid"] = np.isfinite(data["keypoints"]).all(axis=(1, 2, 3))
    data["ik_valid"] = np.zeros(len(attempts), bool)
    indices = np.flatnonzero(data["generation_valid"])
    jobs = ((data["keypoints"][i], data["direction"][i], order, pose) for i in indices)
    for i, (q, diagnostics, valid) in zip(indices, runtime.pool.map(solve_candidate, jobs, chunksize=4), strict=True):
        data["direct_controls"][i] = q
        data["ik_diagnostics"][i] = diagnostics
        data["ik_valid"][i] = valid
    solved = time.monotonic()
    data.update(score_pose(runtime.selector, cloud, data, pose, order, runtime.hand))
    data["winners"] = select_five(data["logit"], data["valid"])
    data.update(cloud, native_to_spec=np.asarray(order), joint_names=np.asarray(names), world_from_object=pose,
                generation_errors=np.array(encode(reasons)))
    data["init_candidate_limit"] = np.array(limit)
    data["score_batch_limit"] = np.array(256)
    data["seconds"] = np.array([generated-start, solved-generated, time.monotonic()-solved])
    return data


def atomic_file(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            # Reject competing publication. A killed process may leave an unreferenced tmp file.
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_pose(path, identity, slots):
    with np.load(path, allow_pickle=False) as f:
        if json.loads(f["identity"].item()) != identity:
            raise ValueError("Foreign five-choice input identity")
        data = {k: f[k] for k in f.files if k != "identity"}
    attempts = expand(slots)
    if (data["id"].tolist() != [a["id"] for a in attempts]
            or not np.array_equal(data["noise_seed"], np.array([a["noise_seed"] for a in attempts], np.uint64))
            or not np.array_equal(data["direction"], np.array([a["direction"] for a in attempts], np.float32))
            or not np.array_equal(data["winners"], select_five(data["logit"], data["valid"]))
            or (data["valid"] & ~data["ik_valid"]).any() or (data["ik_valid"] & ~data["generation_valid"]).any()):
        raise ValueError("Invalid five-choice allocation or selected index")
    if identity.get("selection_policy") == "tabletop-top1-of-five/v2":
        check_grasp_frames(data)
    return data


def check_grasp_frames(data):
    q, diagnostics, attempted = (data[k] for k in ("direct_controls", "ik_diagnostics", "ik_frame_attempted"))
    if (attempted.dtype != np.bool_ or attempted.shape != q.shape[:2] or attempted[:, (0, 2)].any()
            or not np.array_equal(attempted[:, 1], data["generation_valid"])
            or not np.isnan(q[:, (0, 2)]).all() or not np.isnan(diagnostics[:, (0, 2)]).all()
            or not np.array_equal(data["ik_valid"], attempted[:, 1] & np.isfinite(q[:, 1]).all(axis=1))):
        raise ValueError("Invalid grasp-only frame mask or direct controls")


def selected_inputs(slots, data):
    arrays, rows = allocation(slots)
    if "ik_frame_attempted" in data:
        arrays["ik_frame_attempted"] = np.zeros((len(slots), 3), bool)
    for i, winner in enumerate(data["winners"]):
        row = rows[i]
        row["selected_id"] = None
        row["selected_index"] = None
        if winner < 0:
            row["generation"] = dict(status="UNKNOWN", reason="no_valid_evaluator_input")
            continue
        row.update(selected_id=str(data["id"][winner]), selected_index=int(winner % 5),
                   generation=dict(status="PASS"), ik=dict(status="PASS"))
        if "ik_frame_attempted" in arrays:
            arrays["ik_frame_attempted"][i] = data["ik_frame_attempted"][winner]
        for k in ("direction", "noise_seed", "keypoints", "direct_controls", "ik_diagnostics"):
            arrays[k][i] = data[k][winner]
    return arrays, rows, data["native_to_spec"].tolist()


def seal_scene(folder, identity, poses, build, *, build_many=None):
    """Under a scene lock, reuse each completed pose and verify the full manifest before physics."""
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder/"COMMIT.json"
    with pose_lock(folder), ExitStack() as cleanup:
        old = json.loads(manifest.read_text()) if manifest.exists() else None
        if old is None and any(next(folder.parent.glob(pattern), None) is not None
                               for pattern in ("pose*/COMMIT.json", "pose*.refined.npz", "physics-*")):
            raise ValueError("Physics evidence exists without the sealed selection manifest")
        if old is not None and old["identity"] != identity:
            raise ValueError("Foreign five-choice scene")
        stream = None
        if old is None and build_many is not None:
            missing = [(p, a) for p, a in poses
                       if not (folder / ("pose%03d.npz" % p["official_pose_index"])).exists()]
            stream = cleanup.enter_context(closing(build_many(missing)))
        files = {}
        stats = dict(generated=0, slots=0, selected=0, bytes=0, valid_generation=0)
        seconds = np.zeros(3)
        for pose, slots in poses:
            pid = pose["official_pose_index"]
            path = folder/f"pose{pid:03d}.npz"
            key = dict(identity, pose=pid, scene_sha256=pose["scene_sha256"])
            if old is not None and (not path.is_file() or old["files"].get(path.name) != sha256(path)):
                raise ValueError("Missing or corrupt sealed pose selection")
            if not path.exists():
                if stream is None:
                    data = build(pose, slots)
                else:
                    built_pid, data = next(stream)
                    if built_pid != pid:
                        raise ValueError("Out-of-order pose selection")
                atomic_file(path, lambda stream: np.savez_compressed(stream, identity=np.array(encode(key)), **data))
            data = read_pose(path, key, slots)
            files[path.name] = sha256(path)
            stats["generated"] += len(data["id"])
            stats["valid_generation"] += int(data["generation_valid"].sum())
            stats["slots"] += len(slots)
            stats["selected"] += int((data["winners"] >= 0).sum())
            stats["bytes"] += path.stat().st_size
            seconds += data["seconds"]
        record = dict(identity=identity, files=files, **stats, seconds=dict(zip(("generation", "ik", "score"), seconds)))
        if old is None:
            atomic_file(manifest, lambda f: f.write((encode(record)+"\n").encode()))
        elif record != old:
            raise ValueError("Conflicting scene selection receipt")
        return record, sha256(manifest)
