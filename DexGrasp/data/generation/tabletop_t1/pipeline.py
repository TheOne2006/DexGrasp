"""Produce and pair one official stable pose using the native C and Tabletop protocols."""
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation

from DexGrasp.data.generation.floating.recovery import isolate_batches, simulation_fault
from DexGrasp.data.generation.floating.worker import clear_device
from DexGrasp.envs.dexonomy.stages.contact_projection import ContactProjector
from DexGrasp.envs.dexonomy.stages.gen_grasp_warp_resident import MixedRefinementCache, refine_grasp_batch_mixed
from DexGrasp.envs.tabletop.quality import gravity_host
from DexGrasp.evaluation.tiny_gpu import solve_candidate
from DexGrasp.evaluation.tiny_tabletop import evaluate_tabletop
from DexGrasp.artifacts import sha256
from DexGrasp.inference.predict import predict
from .records import allocation, encode, save_refined, load_refined
from .scene import physical_settings, scene_inputs


def model_keys(model, cloud, arrays, batch_limit):
    import torch
    ids = range(len(arrays["id"]))
    device = next(model.parameters()).device.type
    def execute(indices):
        direction = arrays["direction"][indices]
        conditions = {k: np.repeat(v[None], len(indices), axis=0) for k,v in cloud.items()}
        conditions["grasp_direction_cmd"] = direction
        noise = torch.stack([torch.randn((3,21,3), generator=torch.Generator(device="cpu").manual_seed(
            int(arrays["noise_seed"][i]))) for i in indices])
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device=="cuda"):
            result = predict(model, conditions, steps=20, candidates=1, noise=noise)
        if tuple(result.shape) != (len(indices),1,3,21,3):
            raise ValueError("T1 did not produce three 21-keypoint poses")
        return result[:,0].float().cpu().numpy()
    def classify(exc):
        return {"message":str(exc)} if isinstance(exc,FloatingPointError) else simulation_fault(exc)
    errors = {}
    def failed(i, why):
        errors[i] = why["message"]
    def save(indices, keys):
        arrays["keypoints"][indices] = keys
    isolate_batches(list(ids), batch_limit, execute, classify, clear_device, save, failed)
    return errors


def joint_layout(hand, host):
    names = [host._model.joint(j).name.removeprefix(host._cfg.hand_prefix)
             for j in range(host._model.njnt) if 7 <= host._model.jnt_qposadr[j] < 29]
    order = [hand.spec["joint_order"].index(n) for n in names]
    if sorted(order) != list(range(22)):
        raise ValueError("Invalid native hand joint order")
    return names, order


def project_inputs(pool, hand, host, projector, scene, arrays, rows, errors):
    names, order = joint_layout(hand, host)
    if list(projector.order) != order:
        raise ValueError("IK and contact projector joint orders differ")
    obj = scene["scene"][scene["task"]["obj_name"]]
    pose = np.asarray(obj["pose"])
    ix = [i for i in range(len(rows)) if i not in errors]
    jobs = ((arrays["keypoints"][i], arrays["direction"][i], order, pose) for i in ix)
    result = pool.map(solve_candidate, jobs, chunksize=4)
    for i, (q, diag, valid) in zip(ix, result, strict=True):
        rows[i]["generation"] = dict(status="PASS")
        arrays["direct_controls"][i] = q
        arrays["ik_diagnostics"][i] = diag
        rows[i]["ik"] = dict(status="PASS" if valid else "UNKNOWN",
                             reason=None if valid else "missing_or_nonfinite_controls")
    for i, why in errors.items():
        rows[i]["generation"] = dict(status="UNKNOWN", reason=why)
    return project_controls(projector, obj, order, arrays, rows), names


def project_controls(projector, obj, order, arrays, rows):
    if list(projector.order) != list(order):
        raise ValueError("Frozen IK and projector joint orders differ")
    pose = np.asarray(obj["pose"])
    W = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
    seeds = {}
    for i, row in enumerate(rows):
        if (row["ik"] or {}).get("status") != "PASS":
            continue
        q = arrays["direct_controls"][i]
        # Pass the stored world-frame grasp with its joint permutation inverted.
        grasp = q[1]
        decoded = dict(R=Rotation.from_quat(grasp[3:7], scalar_first=True).as_matrix(),
                       t=grasp[:3], q=grasp[7:][np.argsort(order)])
        try:
            seed, distance = projector.project(decoded, pose[:3], W, np.asarray(obj["scale"]))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            rows[i]["projection"] = dict(status="UNKNOWN", reason=str(exc))
            continue
        seeds[i] = seed
        arrays["projected_grasp"][i] = seed["grasp_qpos"][0]
        rows[i]["projection"] = dict(status="PASS", template=str(seed["tmpl_name"]),
                                     normalized_joint_distance=distance,
                                     hand_cbody=list(seed["hand_cbody"]), required_cbody=list(seed["required_cbody"]),
                                     hand_cpn_w=np.asarray(seed["hand_cpn_w"]).tolist(),
                                     obj_cpn_w=np.asarray(seed["obj_cpn_w"]).tolist(),
                                     ext_wrench=np.asarray(seed["ext_wrench"]).tolist(),
                                     ext_center=np.asarray(seed["ext_center"]).tolist())
    return seeds


def refine(seeds, cache, cfg, arrays, rows, limit):
    def execute(group):
        return refine_grasp_batch_mixed([seeds[i] for i in group], cfg,
            source_names=[rows[i]["id"] for i in group], world_batch_size=len(group), model_cache=cache)
    def unknown(i, reason):
        rows[i]["refine"] = dict(status="UNKNOWN", reason=reason)
    def save(group, results):
        for i, result in zip(group, results, strict=True):
            metrics = result["metrics"]
            diagnostics = metrics.get("adjustment_diagnostics") or {}
            # Boundary QP can report NaN on failure. JSON null retains missingness.
            diagnostics = {k:(None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v)
                           for k,v in diagnostics.items()}
            if metrics.get("type") == "simulation_error":
                unknown(i, metrics.get("error", "simulation_error"))
            elif not result["success"]:
                rows[i]["refine"] = dict(status="FAILED", reason=metrics.get("failure_stage"), diagnostics=diagnostics)
            else:
                item = result["output_data"]
                q = np.asarray([item[s+"_qpos"][0] for s in ("pregrasp","grasp","squeeze")],np.float32)
                if q.shape != (3,29) or not np.isfinite(q).all():
                    unknown(i,"nonfinite_controls")
                else:
                    arrays["refined_controls"][i] = q
                    rows[i]["refine"] = dict(status="PASS", diagnostics=diagnostics)
    isolate_batches(list(seeds),limit,execute,simulation_fault,clear_device,save,unknown)


def label(rows, answers):
    expected = {r["id"] for r in rows if (r["refine"] or {}).get("status") == "PASS"}
    if set(answers) != expected:
        raise ValueError("Physics candidate IDs differ from executable refined controls")
    for row in rows:
        if row["id"] in answers:
            answer = answers[row["id"]]
            row["lift"] = answer["lift"]
            if row["lift"]["status"] == "LIFTED":
                row.update(fixed=answer["fixed"], ramp=answer["ramp"])


def run_refine(runtime, path, raw, attempts, cloud, limits, selected=None):
    if selected is None:
        arrays, rows = allocation(attempts)
        errors = model_keys(runtime.model, cloud, arrays, limits["init_candidates"])
    cfg = runtime.refine_config
    cache = MixedRefinementCache(cfg,[path],qp_executor=runtime.pool)
    try:
        host = cache.hosts[0]
        refine_settings = physical_settings(host, evaluating=False)
        projector = ContactProjector(host,runtime.families,cfg,runtime.hand.spec["joint_order"],dict(scene=path))
        if selected is None:
            seeds, names = project_inputs(runtime.pool, runtime.hand, host, projector, raw, arrays, rows, errors)
        else:
            arrays, rows, frozen_order = selected
            names, order = joint_layout(runtime.hand, host)
            if order != frozen_order:
                raise ValueError("Selected IK joint order differs from the refinement host")
            obj = raw["scene"][raw["task"]["obj_name"]]
            seeds = project_controls(projector, obj, order, arrays, rows)
        refine(seeds, cache, cfg, arrays, rows, limits["refine_candidates_max"])
    finally:
        cache.close_traditional_qp_pool()
    return arrays, rows, refine_settings, names


def run_pose(runtime, task, pose, path, raw, attempts, geometry, limits, pending, identity):
    cloud, point_seed = scene_inputs(task,pose,raw,geometry)
    if pending.exists():
        arrays, rows, refine_settings, names = load_refined(pending, identity, attempts)
    else:
        arrays, rows, refine_settings, names = run_refine(runtime,path,raw,attempts,cloud,limits)
        save_refined(pending,identity,arrays,rows,refine_settings,names)
    host = gravity_host(path, runtime.eval_config.hand.xml_path)
    eval_settings = physical_settings(host,evaluating=True)
    inputs = [(r["id"],path,arrays["refined_controls"][i]) for i,r in enumerate(rows)
              if (r["refine"] or {}).get("status") == "PASS"]
    journal = pending.with_suffix(f".physics-{time.time_ns()}.jsonl")
    if inputs:
        with journal.open("x") as stream:
            def record(stage, data):
                stream.write(encode(dict(stage=stage, data=data))+"\n")
                stream.flush()
                os.fsync(stream.fileno())
            record("identity", identity)
            answers = evaluate_tabletop(inputs, runtime.eval_config, host,
                                        limits["eval_direction_worlds_max"], on_measurements=record)
        label(rows, answers)
    name = task["object_id"]
    table, = [x for x in raw["scene"].values() if x["type"] == "plane"]
    meta = dict(dataset=task["dataset"], object_id=name, split="train", scale_code=task["scale_code"],
                scale=task["scale"], mesh=task["mesh"], mesh_sha256=task["mesh_sha256"], **pose,
                world_from_object_pose=raw["scene"][name]["pose"], support_pose=table.get("pose",[0,0,0,1,0,0,0]),
                support_size=table.get("size"), point_seed=point_seed, normalization_center_m=
                cloud["object_points"].mean(axis=0,dtype=np.float64).astype(np.float32),
                coordinate_scale_m=.2, keypoints_frame="scaled_object_m", control_frame="world_xyz_wxyz_radians",
                object_assets={k:dict(path=v,sha256=sha256(v)) for k,v in raw["scene"][name].items()
                               if k.endswith("_path")}, native_joint_order=names,
                native_to_spec_indices=[runtime.hand.spec["joint_order"].index(n) for n in names], hand_spec_joint_order=runtime.hand.spec["joint_order"],
                official_from_grasp_rotation=runtime.hand.spec["official_from_grasp_rotation"],
                stage_order=["pregrasp","grasp","squeeze"], h_visible=False, euler_steps=20,
                ik_diagnostic_order=["optimizer_success","joint_limits_valid","reconstruction_error_m",
                                     "palm_registration_error_m"],
                refine_physics=refine_settings, eval_physics=eval_settings,
                eval_model_sha256=host.tabletop_identity["model_sha256"],
                object_mass_kg=float(host._model.body_subtreemass[host._obj_active_bodyid]))
    return meta,cloud,arrays,rows,journal
