"""Run one guarded GPU against an approved Tabletop train shard."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import time

from DexGrasp.artifacts import sha256
from .records import checked_field, encode, fingerprint, groups, pose_lock, publish, verified

TRAIN_SOURCE = "5d53f62f0b7abc837accbf94cb07044938c64da7"


def read(path):
    return json.loads(Path(path).read_text())


def file_ref(ref):
    path = Path(ref["path"]).resolve(strict=True)
    if sha256(path) != ref["sha256"]:
        raise ValueError(f"Asset digest differs: {path}")
    return path


def checkpoint(receipt_path, expected_path):
    receipt = read(receipt_path)
    path = Path(expected_path).resolve(strict=True)
    if (receipt.get("status") != "PASS" or receipt.get("step") != 5000 or
            receipt.get("source") != TRAIN_SOURCE or path.name != "step_005000.pt" or
            Path(receipt["checkpoint"]).resolve(strict=True) != path):
        raise ValueError("Expected the independently accepted T1 step 5000 checkpoint")
    return file_ref(dict(path=str(path), sha256=receipt["sha256"])), receipt["sha256"]


def init_ik(path):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from DexGrasp.evaluation.tiny_gpu import initialize_ik
    initialize_ik(path)


def load_t1(path, device):
    from DexGrasp.models.checkpoint import load_model
    from DexGrasp.models.registry import configure_execution
    from DexGrasp.evaluation.tiny_gpu import condition_keys
    model, state = load_model(path, device)
    c = model.cfg
    if (state["step"] != 5000 or state["source"]["git_commit"] != TRAIN_SOURCE or model.method != "fm" or not c.optional_grasp_conditions or
            tuple(c.state_shape) != (3,21,3) or c.coord_scale_m != .2 or
            set(condition_keys(c)) != {"object_points","scene_points","scene_mask","grasp_direction_cmd"}
            or not (c.use_scene and c.shared_scene_backbone and c.alternate_scene_attention)):
        raise ValueError("Unexpected T1 checkpoint architecture or step")
    configure_execution(model,dict(state["config"],compile_transformer=False))
    return model.eval().requires_grad_(False)


class Runtime:
    def __init__(self, config, model_path, stack):
        from omegaconf import OmegaConf
        from DexGrasp.geometry.hand import URDFHand
        self.model = load_t1(model_path, "cuda")
        spec = file_ref(config["hand_spec"])
        self.hand = URDFHand(spec)
        if sha256(self.hand.urdf_path) != config["urdf_sha256"]:
            raise ValueError("Unexpected FK hand URDF")
        recipe = read(file_ref(config["recipe"]))
        self.families = recipe["families"]
        self.refine_config = r = OmegaConf.create(recipe["refine_config"])
        self.eval_config = e = OmegaConf.create(recipe["eval_config"])
        xml = str(file_ref(config["hand_xml"]))
        r.hand.xml_path = e.hand.xml_path = xml
        r.init_tmpl_dir = config["template_dir"]
        for family in self.families:
            file_ref(dict(path=str(Path(r.init_tmpl_dir)/(family+".npy")),
                          sha256=config["template_sha256"][family]))
        self.pool = stack.enter_context(ProcessPoolExecutor(config["ik_workers"],
            mp_context=multiprocessing.get_context("spawn"), initializer=init_ik, initargs=(str(spec),)))
        r.update(dict(init_kinematics_only=True, retire_finished_pregrasps=True,
                      opening_ramp_steps=15, refine_ccd_multiplier=1, refine_nccdmax=1024,
                      refine_small_batch_capacity=0, refine_nconmax=4096, refine_policy="adjustment_only",
                      refine_min_execution_slots=1, isolate_refine_nonfinite=False,
                      refine_cpu_qp_workers=config["ik_workers"], refine_cpu_qp_executor="process"))
        r.op.grasp.cdist = .001
        r.op.grasp.filter.contact.thre = .002
        r.op.pregrasp.cdist = .045
        r.op.pregrasp.filter.collision.ho_thre = .04
        e.eval_nccdmax = 128


def source_identity(config):
    from DexGrasp import __file__ as package
    root = Path(package).resolve().parent.parent
    manifest = read(file_ref(config["source_manifest"]))
    for name, expected in manifest["files"].items():
        if sha256(root/name) != expected:
            raise ValueError(f"Source file differs from the bundle: {name}")
    return manifest["commit"]


def approved_shard(plan, tasks, output):
    matches = [s for s in plan["shards"] if Path(s["path"]).resolve() == tasks.resolve()]
    if len(matches) != 1 or sha256(tasks) != matches[0]["sha256"] or Path(plan["output"]).resolve() != output.resolve():
        raise ValueError("Shard or destination differs from the frozen production plan")
    return matches[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config","tasks","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args(argv)
    config = read(args.config)
    plan_path = file_ref(config["plan"])
    roster = read(plan_path)
    shard = approved_shard(roster, args.tasks, args.output)
    commit = source_identity(config)
    model_path, model_sha = checkpoint(config["checkpoint_receipt"],config["checkpoint"])
    from DexGrasp.envs.runtime import inspect_runtime
    guarded = inspect_runtime(gpu=True)
    import torch
    from DexGrasp.data.generation.floating.capacity import stage_limits
    from .pipeline import run_pose
    from .scene import bound_scene, mesh_geometry
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    if uuid != shard["uuid"]:
        raise ValueError("Guarded GPU UUID differs from the assigned shard")
    timing = dict(config_sha256=sha256(args.config), checkpoint_sha256=model_sha, source_commit=commit,
                  checkpoint=str(model_path), hand_spec=config["hand_spec"], hand_xml=config["hand_xml"],
                  urdf_sha256=config["urdf_sha256"], recipe=config["recipe"], plan_sha256=roster["plan_sha256"],
                  bound_roster_sha256=sha256(plan_path), training_source=TRAIN_SOURCE,
                  control_policy="sharpa-squeeze-c/v1", ik_policy="finite-three-controls/v2",
                  physics_profile=guarded["environment_profile"], physics_versions=guarded["versions"],
                  lift_protocol="tabletop-squeeze-relative/v1", fixed_protocol="world-1mg-squeeze-relative/v1",
                  ramp_protocol="tabletop-squeeze-relative/v1")
    failures = 0
    with ExitStack() as stack:
        runtime = Runtime(config,model_path,stack)
        lines = stack.enter_context(args.tasks.open())
        for line in lines:
            task = json.loads(line)
            geometry = None
            for pose, attempts in groups(task):
                pid = pose["official_pose_index"]
                folder = args.output/task["dataset"]/checked_field(task["object_id"])/("scale"+task["scale_code"])/f"pose{pid:03d}"
                identity = dict(**timing, task=fingerprint(task), pose=pid, count=len(attempts))
                with pose_lock(folder):
                    pending = folder.parent/(folder.name+".refined.npz")
                    if verified(folder,identity,attempts):
                        pending.unlink(missing_ok=True)
                        continue
                    started = time.monotonic()
                    try:
                        if geometry is None:
                            geometry = mesh_geometry(task)
                        with bound_scene(task,pose) as (path,raw):
                            limits = stage_limits(config["execution"],torch.cuda.mem_get_info()[0])
                            meta, cloud, arrays, rows, journal = run_pose(runtime,task,pose,path,raw,attempts,geometry,limits,pending,identity)
                    except (FileNotFoundError, ValueError) as exc:
                        # Source/scene failures never become fabricated lift negatives.
                        failures += 1
                        failure = dict(identity=identity, source=pose, error_type=type(exc).__name__,
                                       reason=str(exc), unresolved_ids=[a["id"] for a in attempts])
                        receipt = folder.parent/(folder.name+f".error-{time.time_ns()}.json")
                        receipt.write_text(encode(failure)+"\n")
                        print(encode(dict(unresolved=str(receipt), count=len(attempts))),flush=True)
                        continue
                    meta.update(identity=identity, gpu_uuid=uuid, worker_pid=os.getpid(),
                                seconds=time.monotonic()-started)
                    publish(folder,identity,meta,cloud,arrays,rows)
                    journal.unlink(missing_ok=True)
                    pending.unlink(missing_ok=True)
                    print(encode(dict(committed=str(folder), count=len(rows), seconds=meta["seconds"])),flush=True)
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
