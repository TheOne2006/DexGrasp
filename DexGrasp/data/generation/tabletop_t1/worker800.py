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


T3_TRAIN_SOURCE = "5325ffe7c8b26aee5b024670feb0f9054bd502bd"
T3_CHECKPOINTS = {
    "490304d2a378453514405dbfb3b67d011365cc54ad6e769b2ad7d8d692ac7288": (5000, T3_TRAIN_SOURCE),
    "6204ba97a1db6249b951de7d7b95527dcc48d8e974cf9900bd664315c1241e50": (10000, T3_TRAIN_SOURCE),
}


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
    step, source = T3_CHECKPOINTS.get(receipt.get("sha256"), (10000, TRAIN_SOURCE))
    if (receipt.get("status") != "PASS" or receipt.get("step") != step or
            receipt.get("source") != source or path.name != f"step_{step:06d}.pt" or
            Path(receipt["checkpoint"]).resolve(strict=True) != path):
        raise ValueError("Expected an accepted Tabletop checkpoint")
    return file_ref(dict(path=str(path), sha256=receipt["sha256"])), receipt["sha256"]


def init_ik(path):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from DexGrasp.evaluation.tiny_gpu import initialize_ik
    initialize_ik(path)


def load_t1(path, device, expected=(10000, TRAIN_SOURCE)):
    from DexGrasp.models.checkpoint import load_model
    from DexGrasp.models.registry import configure_execution
    from DexGrasp.evaluation.tiny_gpu import condition_keys
    model, state = load_model(path, device)
    c = model.cfg
    if ((state["step"], state["source"]["git_commit"]) != expected or model.method != "fm" or not c.optional_grasp_conditions or
            tuple(c.state_shape) != (3,21,3) or c.coord_scale_m != .2 or
            set(condition_keys(c)) != {"object_points","scene_points","scene_mask","grasp_direction_cmd"}
            or not (c.use_scene and c.shared_scene_backbone and c.alternate_scene_attention)):
        raise ValueError("Unexpected Tabletop checkpoint architecture or step")
    configure_execution(model,dict(state["config"],compile_transformer=False))
    return model.eval().requires_grad_(False)


class Runtime:
    def __init__(self, config, model_path, stack, expected=(10000, TRAIN_SOURCE)):
        from omegaconf import OmegaConf
        from DexGrasp.geometry.hand import URDFHand
        self.model = load_t1(model_path, "cuda", expected)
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


def main(argv,control):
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
    policy = config.get("selection_policy")
    from .selection import POLICY
    from .grasp_pipeline import POLICY as FAST_POLICY
    from DexGrasp.models.tabletop_selector import EVALUATOR_SHA256, T2_SHA256
    known_generator = model_sha == T2_SHA256 or model_sha in T3_CHECKPOINTS
    if policy is not None or config.get("evaluator") is not None:
        if policy not in (POLICY, FAST_POLICY) or not known_generator or config["evaluator"]["sha256"] != EVALUATOR_SHA256:
            raise ValueError("Invalid five-choice protocol, generator or evaluator")
        parent = config.get("evaluator_parent", dict(path=str(model_path), sha256=model_sha))
        if parent["sha256"] != T2_SHA256:
            raise ValueError("Expected T2@10k as the evaluator backbone")
        parent_path = file_ref(parent)
    elif known_generator:
        raise ValueError("This generator requires a five-choice policy")
    expected = T3_CHECKPOINTS.get(model_sha, (10000, TRAIN_SOURCE))
    from DexGrasp.envs.runtime import inspect_runtime
    guarded = inspect_runtime(gpu=True)
    import torch
    from DexGrasp.data.generation.floating.capacity import stage_limits
    from .pipeline import run_pose
    from .scene import bound_scene, mesh_geometry
    if policy and (roster.get("selection_policy") != policy or
                   roster.get("generated_budget") != 4000 * roster["tasks"]):
        raise ValueError("Plan does not authorize five draws per physical direction slot")
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    if uuid != shard["uuid"]:
        raise ValueError("Guarded GPU UUID differs from the assigned shard")
    timing = dict(config_sha256=sha256(args.config), checkpoint_sha256=model_sha, source_commit=commit,
                  checkpoint=str(model_path), hand_spec=config["hand_spec"], hand_xml=config["hand_xml"],
                  urdf_sha256=config["urdf_sha256"], recipe=config["recipe"], plan_sha256=roster["plan_sha256"],
                  bound_roster_sha256=sha256(plan_path), training_source=expected[1],
                  control_policy="sharpa-squeeze-c/v1", ik_policy="finite-three-controls/v2",
                  physics_profile=guarded["environment_profile"], physics_versions=guarded["versions"],
                  lift_protocol="tabletop-squeeze-relative/v1", fixed_protocol="world-1mg-squeeze-relative/v1",
                  ramp_protocol="tabletop-squeeze-relative/v1")
    failures = 0
    with ExitStack() as stack:
        runtime = Runtime(config,model_path,stack,expected)
        if policy:
            from DexGrasp.models.tabletop_selector import TabletopSelector
            runtime.selector = TabletopSelector(parent_path, file_ref(config["evaluator"]), "cuda")
            timing.update(selection_policy=policy, evaluator_sha256=config["evaluator"]["sha256"])
            if policy == FAST_POLICY:
                timing.update(ik_policy="finite-grasp-control/v1", evaluator_parent_sha256=T2_SHA256)
        lines = stack.enter_context(args.tasks.open())
        for line in lines:
            if (args.config.parent / "DRAIN").exists(): break
            task = json.loads(line)
            assert roster['budget']==800 and roster['attempts']==800*roster['tasks']
            n=control/'scenes'/fingerprint(task)
            if (n/'ISOLATED.json').exists():continue
            if (n/'DONE.json').exists():
                assert read(n/'DONE.json')['config']==timing['config_sha256']
                continue
            n.mkdir(exist_ok=True,parents=True)
            print('BEGIN800 '+str(n),flush=True)
            started=time.time()
            r=run800(runtime,task,args.output,timing,config,uuid,control)
            from ..jobs.shared_eval25 import seal
            base=args.output/task['dataset']/task['object_id']/("scale"+task["scale_code"])
            ids=set();lift=score=0;seals={};size=0
            for p,candidates in groups(task,800):
                folder=base/('pose%03d'%p['official_pose_index'])
                raw=read(folder/'COMMIT.json');ident=raw['identity']
                assert ident['config_sha256']==timing['config_sha256'] and ident['task']==n.name and ident['pose']==p['official_pose_index']
                rows=[json.loads(x) for x in (folder/'rows.jsonl').read_text().splitlines()]
                assert [x['id'] for x in rows]==[x['id'] for x in candidates] and len(rows)==raw['count']
                ids.update(x['id'] for x in rows)
                lift+=sum((x['lift'] or {}).get('status')=='LIFTED' for x in rows)
                score+=sum((x['ramp'] or {}).get('score') is not None for x in rows)
                seals[folder.name]=sha256(folder/'COMMIT.json')
                size+=sum((folder/f).stat().st_size for f in raw['files'])
            assert len(ids)==800
            rec=dict(at=time.time(),start=started,attempts=800,lifted=lift,measured=score,bytes=size,worker=os.getpid(),uuid=uuid,
                     dataset=task['dataset'],folder=str(base),config=timing['config_sha256'],seals=seals,stages=r)
            if policy:
                choice = read(base/"selection"/"COMMIT.json")
                rec.update(selection_sha256=sha256(base/"selection"/"COMMIT.json"),
                           generated=choice["generated"], selected=choice["selected"],
                           selection_bytes=choice["bytes"], selection_seconds=choice["seconds"])
            seal(n/'DONE.json',rec)
            print('DONE800 '+encode(rec),flush=True)
            if (control/'PILOT').exists():
                receipts=[read(q) for q in (control/'scenes').glob('*/DONE.json')]
                if len(receipts)>=4 and (len({v['dataset'] for v in receipts})==2 or len(receipts)>=10):
                    until=time.time()+1200
                    while (control/'PILOT').exists() and not (control/'DRAIN').exists():
                        if time.time()>until:return 0
                        time.sleep(2)
    return 0
def run800(runtime,task,output,timing,config,uuid,control):
    import torch, numpy as np
    from .pipeline import run_refine,label,scene_inputs,physical_settings
    from .records import save_refined,load_refined
    from .scene import mesh_geometry,bound_scene
    from ..floating.capacity import stage_limits
    from ..jobs.shared_eval25 import ev,shared,SharedFactory,journal
    from ..jobs.pose_eval25 import AXIS_ORDER
    base=output/task["dataset"]/checked_field(task["object_id"])/("scale"+task["scale_code"])
    start=time.monotonic();poses=groups(task,800);todo=[];hosts=[];index={};inputs=[];geometry=None
    assert sum(len(a) for _,a in poses)==800
    choice_identity = None
    if timing.get("selection_policy"):
        from .selection import seal_scene, build_pose, read_pose, selected_inputs
        geometry = mesh_geometry(task)
        choice_identity = dict(timing, task=fingerprint(task), budget=800, choices=5)
        def build(pose, slots):
            with bound_scene(task, pose) as (path, raw):
                cloud, _ = scene_inputs(task, pose, raw, geometry)
                limit = stage_limits(config["execution"], torch.cuda.mem_get_info()[0])["init_candidates"]
                return build_pose(runtime, path, raw, slots, cloud, limit)
        from . import grasp_pipeline
        bulk = None
        if timing["selection_policy"] == grasp_pipeline.POLICY:
            from .pipeline import joint_layout
            from DexGrasp.envs.dexonomy.stages.gen_grasp_warp_resident import _make_refinement_host
            def prepare(pose):
                with bound_scene(task, pose) as (path, raw):
                    cloud, _ = scene_inputs(task, pose, raw, geometry)
                    host = _make_refinement_host(runtime.refine_config, path, mixed=True)
                    names, order = joint_layout(runtime.hand, host)
                    limit = stage_limits(config["execution"], torch.cuda.mem_get_info()[0])["init_candidates"]
                    return cloud, raw["scene"][task["object_id"]]["pose"], names, order, limit
            def bulk(missing):
                return grasp_pipeline.build_many(runtime, missing, prepare)
        choice, digest = seal_scene(base/"selection", choice_identity, poses, build, build_many=bulk)
        if choice["slots"] != 800 or choice["generated"] != 4000:
            raise ValueError("Incomplete Tabletop selection budget")
        timing = dict(timing, selection_sha256=digest)
    refine_start=time.monotonic()
    with ExitStack() as stack:
        for pose,attempts in poses:
            pid=pose["official_pose_index"];folder=base/f'pose{pid:03d}'
            stack.enter_context(pose_lock(folder))
            identity=dict(**timing,task=fingerprint(task),pose=pid,count=len(attempts),budget=800,layout="shared-v1")
            if verified(folder,identity,attempts):continue
            pending=base/(folder.name+".refined.npz")
            if geometry is None:geometry=mesh_geometry(task)
            path,raw=stack.enter_context(bound_scene(task,pose))
            cloud,point_seed=scene_inputs(task,pose,raw,geometry)
            if pending.exists():
                arrays,rows,refine_settings,names=load_refined(pending,identity,attempts)
            else:
                print("STAGE800 refine "+str(pid),flush=True)
                limits=stage_limits(config["execution"],torch.cuda.mem_get_info()[0])
                selected = None
                if choice_identity is not None:
                    key = dict(choice_identity, pose=pid, scene_sha256=pose["scene_sha256"])
                    frozen = read_pose(base/"selection"/(folder.name+".npz"), key, attempts)
                    if any(not np.array_equal(frozen[k], v) for k, v in cloud.items()):
                        raise ValueError("Observation differs from frozen choices")
                    selected = selected_inputs(attempts, frozen)
                arrays,rows,refine_settings,names=run_refine(runtime,path,raw,attempts,cloud,limits,selected)
                save_refined(pending,identity,arrays,rows,refine_settings,names)
            todo.append((pid,folder,identity,pose,path,raw,cloud,point_seed,arrays,rows,refine_settings,names,pending))
        if not todo:return
        mark=time.monotonic()
        ev.WarpFactory=SharedFactory
        for i,(pid,folder,identity,pose,path,raw,cloud,point_seed,arrays,rows,refine_settings,names,pending) in enumerate(todo):
            host=shared(hosts[0],path,raw) if hosts else ev.quality.gravity_host(path,runtime.eval_config.hand.xml_path)
            assert np.array_equal(host._model.opt.gravity,[0,0,-9.8]) and host._model.opt.timestep==.004
            hosts.append(host)
            for a,row in enumerate(rows):
                if (row["refine"] or {}).get("status")=="PASS":
                    uid=row['id'];assert uid not in index
                    index[uid]=i;inputs.append((uid,path,arrays['refined_controls'][a]))
        dest=base/f'physics-{time.time_ns()}';dest.mkdir()
        def trace(stage,group):
            if not group:
                print("STAGE800 "+stage,flush=True);return
            worlds=([(key,None) for key in group] if stage in ('prepare','precheck','lift') else group)
            mapped=[(todo[index[key]][0],key,None if axis is None else AXIS_ORDER[axis]) for key,axis in worlds]
            fn=dest/f'{stage}-{time.time_ns()}.json'
            with fn.open('x') as f:
                f.write(encode(mapped));f.flush();os.fsync(f.fileno())
            print("WORLD800 "+str(fn),flush=True)
        def record(stage,data):
            journal(dest/'measurements.jsonl',dict(stage=stage,data=data))
        limit=stage_limits(config["execution"],torch.cuda.mem_get_info()[0])["eval_direction_worlds_max"]
        answers=ev.evaluate_tabletop(inputs,runtime.eval_config,hosts[0],limit,binding=(hosts,index),trace=trace,on_measurements=record) if inputs else {}
        assert set(answers)==set(index)
        end=time.monotonic()
        for host,(pid,folder,identity,pose,path,raw,cloud,point_seed,arrays,rows,refine_settings,names,pending) in zip(hosts,todo,strict=True):
            label(rows,{r['id']:answers[r['id']] for r in rows if r['id'] in answers})
            eval_settings=physical_settings(host,evaluating=True)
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

            meta.update(identity=identity,gpu_uuid=uuid,worker_pid=os.getpid(),seconds=time.monotonic()-start)
            publish(folder,identity,meta,cloud,arrays,rows)
            pending.unlink(missing_ok=True)
            print(encode(dict(committed=str(folder),count=len(rows),seconds=time.monotonic()-start)),flush=True)
        return dict(folder=str(base),eligible=len(inputs),lifted=sum(x['lift']['status']=='LIFTED' for x in answers.values()),refine=mark-refine_start,physics=end-mark,publish=time.monotonic()-end,seconds=time.monotonic()-start,limit=limit)
