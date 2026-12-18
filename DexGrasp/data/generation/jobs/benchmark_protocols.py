"""Additional paired workloads for the guarded control benchmark.

The fixed-IK production replay includes asset verification, the real scene journal,
GPU evaluation, scoring and compressed publication. The full train-only benchmark
also generates proposals, runs IK, projects contacts and refines each grasp.
"""
import atexit
import csv
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def tabletop(cfg):
    """Batch the frozen Tabletop request. Keep invalid inputs in the denominator."""
    from DexGrasp.data.generation.floating.config import sha256
    from DexGrasp.envs.tabletop import protocol
    from DexGrasp.evaluation.prediction_eval import candidate_data, load_request

    request = load_request(cfg["tabletop"])
    if request["protocol"] != "tabletop" or sha256(request["hand_xml"]) != sha256(cfg["hand"]):
        raise ValueError("Expected a Tabletop request and identical hand XML")
    hosts, mapping, entries, indices, result = [], {}, [], [], {}
    steps = 0
    candidates = request["candidates"][:cfg.get("tabletop_limit")]
    for row in candidates:
        key = f"{row['sample_index']}/{row['candidate_index']}"
        if row.get("invalid_reason"):
            result[key] = dict(status="INVALID", passes=None, reason=row["invalid_reason"])
            continue
        path = row["scene"]
        if path not in mapping:
            mapping[path] = len(hosts)
            hosts.append(protocol.make_host(path, request["hand_xml"]))
        host = hosts[mapping[path]]
        try:
            data = candidate_data(row, request["joint_names"], host)
        except ValueError as exc:
            if str(exc) != "grasp: joint outside model limits":
                raise
            result[key] = dict(status="INVALID", passes=None, reason=str(exc))
            continue
        entries.append(dict(id=key, data=data))
        indices.append(mapping[path])
        # Each segment has five 20 ms commands. After lifting, settle for 50 steps.
        steps += 25 * len(protocol.slide_plan(host, data)["segments"]) + 50
    if not entries:
        raise ValueError("No executable Tabletop inputs")
    report = protocol.evaluate(entries, hosts, indices, backend="warp",
                               batch_size=cfg.get("world_limit", 6 * len(entries)))
    if report.get("simulation_errors"):
        raise RuntimeError("Incomplete Tabletop physics benchmark")
    for slide, combined in zip(report["slide"], report["combined"], strict=True):
        key = combined["candidate_id"]
        if key != slide["candidate_id"] or key in result:
            raise RuntimeError("Unexpected Tabletop result identity")
        result[key] = dict(status="MEASURED", passes=combined["passes"], slide=slide, directions=[])
    for item in report["directions"]:
        result[item["candidate_id"]]["directions"].append(item)
    if len(result) != len(candidates):
        raise RuntimeError("Missing Tabletop candidates")
    policy = report["protocol"]
    steps += len(report["directions"]) * policy["holds"] * policy["steps_per_hold"]
    return result, steps


def _inventory(path, wanted):
    scenes = {}
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["scene"] in wanted:
                scenes[row["scene"]] = row
            if len(scenes) == len(wanted):
                break
    if set(scenes) != set(wanted):
        raise ValueError("Missing scene in frozen benchmark inventory")
    return scenes


def production(cfg, rows):
    """Exercise floating.worker.produce in its replay-from-fixed-controls mode."""
    from DexGrasp.data.generation.floating import records, worker
    from DexGrasp.data.generation.floating.sampling import samples
    from DexGrasp.envs.closed_loop import mode
    from DexGrasp.envs.dexonomy.stages.floating_force_ramp import PROTOCOL_VERSION

    by_scene = {}
    for key, path, q in rows:
        by_scene.setdefault(path, []).append((key, q))
    inventory = _inventory(cfg["inputs"], by_scene)
    recipe = dict(eval_config=dict(
        warp_device="cuda:0", obj_mass=.1, hand=dict(xml_path=cfg["hand"]),
        op=dict(miu_coef=[.6, .02], hard=False, noslip_iterations=0,
                trans_thre=.05, rot_thre=15, skip_pregrasp=False)))
    results, steps = {}, 0
    identity = dict(workload="frozen-ik-replay", grasp_control=mode())
    with TemporaryDirectory(dir=os.environ.get("DEXONOMY_AUDIT_ROOT")) as tmp:
        source, root = Path(tmp) / "inputs", Path(tmp) / "replay"
        for path, group in by_scene.items():
            row = inventory[path]
            scene = dict(dataset="benchmark", object_id=row["oid"], scale_code="frozen",
                         split=row["source"], scene=path, scene_sha256=row["scene_sha256"],
                         mesh=row["mesh"], mesh_sha256=row["mesh_sha256"])
            # The production loader verifies its sequential IDs. Preserve the
            # original frozen IDs separately, without sampling directions or poses.
            sampling = dict(seed=42, directions_per_scene=1, samples_per_direction=len(group),
                            directions="native_template")
            controls = []
            for slot, (key, q) in zip(samples(scene, sampling), group, strict=True):
                poses = dict(zip(("pregrasp", "grasp", "squeeze"),
                                 np.asarray(q, dtype=np.float32).tolist(), strict=True))
                controls.append(dict(id=slot["id"], frozen_id=key, controls=poses,
                                     init=dict(status="FROZEN_IK"), refine=None))
            records.atomic_json(records.scene_path(source, scene), dict(
                dataset=scene["dataset"], object_id=scene["object_id"],
                scale_code=scene["scale_code"], candidates=controls))
            limit = cfg.get("world_limit", 6 * len(group))
            config = dict(sampling=sampling, pipeline=dict(eval=dict(protocol=PROTOCOL_VERSION)),
                          execution=dict(batch_size=dict(eval_direction_worlds_max=limit)))
            worker.produce(config, scene, recipe, None, root, identity, "benchmark", source=source)
            saved = records.read_scene(root, scene)
            if saved["cpu_pending"] or saved["run_identity"] != identity:
                raise RuntimeError("Incomplete or foreign production result")
            steps += saved["launched_eval_world_steps"]
            for item in saved["candidates"]:
                result = item["eval"]
                if result["score"] is None or len(result["directions"]) != 6:
                    raise RuntimeError("Missing direction in production evaluation")
                results[item["frozen_id"]] = result
    if len(results) != len(rows) or set(results) != {key for key, _, _ in rows}:
        raise RuntimeError("Production input/output identities differ")
    return results, steps


@lru_cache(maxsize=1)
def _production_runtime(path):
    """Like a long-running worker, keep the model and CPU IK pool after warmup."""
    from DexGrasp.data.generation.floating.config import load_config
    from DexGrasp.data.generation.floating.init.model_guided import ModelGuidedInit

    config, scenes, recipe = load_config(path)
    if len(scenes) != 1 or scenes[0]["split"] != "train":
        raise ValueError("Full benchmark expects a single training scene")
    if config["execution"]["cpu_threads_per_worker"] > len(os.sched_getaffinity(0)):
        raise RuntimeError("Production benchmark CPU budget exceeds guard allocation")
    initializer = ModelGuidedInit(config)
    atexit.register(initializer.close)
    return config, scenes[0], recipe, initializer


def refined_production(cfg, rows=None):
    """Time real generation through publication. Count all attempts and report eval steps.

    The scene, checkpoint and 200 input seeds come solely from the validated
    production config. Do not pass held-out IK rows to the generation workload.
    """
    from DexGrasp.data.generation.floating import records, worker
    from DexGrasp.data.generation.floating.config import sha256
    from DexGrasp.data.generation.floating.run import committed
    from DexGrasp.envs.closed_loop import mode

    if rows is not None:
        raise ValueError("Use a train-only production config for generation")
    path = Path(cfg["production_config"]).resolve(strict=True)
    config, scene, recipe, initializer = _production_runtime(path)
    identity = dict(workload="full-production", grasp_control=mode(), config=sha256(path))
    with TemporaryDirectory(dir=os.environ.get("DEXONOMY_AUDIT_ROOT")) as tmp:
        root = Path(tmp)
        worker.produce(config, scene, recipe, initializer, root, identity, "benchmark")
        artifact = committed(root, scene, identity)
        if artifact.get("pending") or artifact.get("quarantined"):
            raise RuntimeError("Production benchmark has unmeasured attempts")
        saved = records.read_scene(root, scene)
    results = {}
    for row in saved["candidates"]:
        init, refine, measured = row["init"], row["refine"] or {}, row["eval"]
        if bool(measured) != bool(row["controls"]):
            raise RuntimeError("Unexpected missing or extra evaluation")
        if measured and (measured["score"] is None or len(measured["directions"]) != 6):
            raise RuntimeError("Incomplete force-ramp evaluation")
        results[row["id"]] = dict(
            init=init["status"], refine=refine.get("success"), reason=refine.get("reason"),
            noise_seed=row["noise_seed"], template=row.get("template"),
            controls_sha256=hashlib.sha256(records.encode(row["controls"])).hexdigest(),
            score=measured["score"] if measured else None,
            directions=measured["directions"] if measured else {},
        )
    if len(results) != len(saved["candidates"]) or not saved["launched_eval_world_steps"]:
        raise RuntimeError("Missing measured candidates or duplicate IDs")
    return results, saved["launched_eval_world_steps"]
