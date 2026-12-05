"""Resolve the task roster, asset catalog and physics recipe before using a GPU."""

import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Asset digest differs: {path}")


def referenced_file(directory, ref):
    path = (directory / ref["path"]).resolve(strict=True)
    verify(path, ref["sha256"])
    return path


def positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def load_config(path, objects=None):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    base = path.parent
    assets = config["assets"]
    stages = config["pipeline"]
    if config["output"].get("controls") != ["pregrasp","grasp","squeeze"] or config["output"].get("store_curves") is not False:
        raise ValueError("Output requires exactly three endpoints and summary-only evaluation")
    if config["schema"] != "grasp-pipeline/v1":
        raise ValueError("Unknown grasp pipeline configuration")
    init = stages["init"]["method"]
    sampling = config["sampling"]
    if init not in ("model_guided", "dexonomy"):
        raise ValueError(f"Unknown initializer: {init}")
    direction_mode = "uniform_sphere" if init == "model_guided" else "native_template"
    if sampling["directions"] != direction_mode or sampling["resample"] or sampling["sample_h"]:
        raise ValueError(f"{init} requires {direction_mode} and a fixed attempt budget")
    for name in ("directions_per_scene", "samples_per_direction"):
        positive(sampling[name], name)
    if type(sampling["seed"]) is not int:
        raise ValueError("Expected an integer run seed")
    if init == "model_guided":
        from DexGrasp.data.generation.floating.init.stage_admission import LEGACY, SQUEEZE_DIAGNOSTIC
        model_init = stages["init"]
        family = model_init.get("model_family", "frozen_grasp_residual")
        if family not in ("keypoint_flow", "frozen_grasp_residual"):
            raise ValueError("Unsupported model-guided init family")
        policy = model_init.get("admission_policy", LEGACY)
        if policy not in (LEGACY, SQUEEZE_DIAGNOSTIC) or (family == "keypoint_flow" and policy != SQUEEZE_DIAGNOSTIC):
            raise ValueError("Incompatible model family and IK admission policy")
        if sampling["surface_points"] != 1024 or stages["init"]["autocast"] != "bf16":
            raise ValueError("Model initialization requires 1024 input points and bf16 autocast")
        positive(stages["init"]["sampler_steps"], "sampler_steps")
    else:
        for field in ("surface_samples", "inplane_samples"):
            positive(stages["init"][field], field)
    if stages["refine"]["method"] != "dexonomy_c":
        raise ValueError("Unknown refinement method")
    if stages["control"]["protocol"] != "model_eval_three_endpoints_v1":
        raise ValueError("Expected the three-endpoint controller shared with model evaluation")
    timing = stages["control"]
    expected = {"pregrasp_to_grasp_s": .4, "grasp_to_squeeze_s": .1,
                "control_update_s": .02, "squeeze_hold_before_eval_s": 0.}
    if any(timing.get(k) != v for k, v in expected.items()):
        raise ValueError("Controller timings disagree with its protocol version")
    environment = config['task'].get('environment', 'floating')
    if environment not in ('tabletop','floating'):
        raise ValueError('Expected floating or tabletop environment')
    tabletop = environment == 'tabletop'
    model_environment = stages['init'].get('input_environment', 'floating')
    if model_environment not in (('floating','tabletop') if tabletop else ('floating',)):
        raise ValueError('Unsupported init input environment')
    if tabletop and 'input_environment' not in stages['init']:
        raise ValueError('Choose the Tabletop init input environment explicitly')
    if model_environment == 'tabletop':
        import math
        half_width = stages['init'].get('table_patch_half_width_m', 0.)
        if not math.isfinite(half_width) or half_width <= 0:
            raise ValueError('Choose a positive metric half-width for sampling the support plane')
    quality_protocol = 'tabletop-squeeze-relative/v1' if tabletop else 'object-local-first-boundary/v1'
    mode = stages["eval"]["protocol"]
    if (mode, stages["eval"]["mode"]) not in (
            (quality_protocol, "quality"), ("six_direction_stability/v1", "stability")):
        raise ValueError("Evaluation mode and protocol differ")
    score = stages["eval"].get("score")
    if (mode, score) not in ((quality_protocol, "softmin_equal_t2_v1"),
                             ("six_direction_stability/v1", None)):
        raise ValueError(f"Unsupported evaluation and score: {mode}, {score}")
    execution = config["execution"]
    if type(execution.get("stage_timings", False)) is not bool:
        raise ValueError("stage_timings must be boolean")
    if type(execution.get("resident_worker", False)) is not bool:
        raise ValueError("resident_worker must be boolean")
    if execution.get("resident_worker") and tabletop:
        raise ValueError("resident_worker currently supports Floating only")
    if type(execution.get("quarantine_refine_capacity", False)) is not bool:
        raise ValueError("quarantine_refine_capacity must be boolean")
    execution["gpu_lock_dir"] = str((base / execution["gpu_lock_dir"]).resolve())
    if "guard_directory" in execution:
        execution["guard_directory"] = str((base / execution["guard_directory"]).resolve())
    if execution["backend"] != "mjwarp":
        raise ValueError("This pipeline runs refinement and evaluation on MJWarp")
    if not execution["devices"] or any(type(d) is not int or d < 0 for d in execution["devices"]):
        raise ValueError("Expected a list of physical GPU indices")
    positive(execution["cpu_threads_per_worker"], "cpu_threads_per_worker")
    from ..jobs.resource_memory import POLICIES
    if execution.get("host_memory_policy", "clean_inactive_file_v2") not in POLICIES:
        raise ValueError("Unknown host memory policy")
    qp_executor = execution.get("refine_qp_executor", "serial")
    if qp_executor not in ("serial", "ik_pool") or (qp_executor == "ik_pool" and init != "model_guided"):
        raise ValueError("C QP requires serial execution or a model-guided IK pool")
    workers = positive(execution.get("ik_processes_per_worker", 1), "ik_processes_per_worker")
    if workers > execution["cpu_threads_per_worker"]:
        raise ValueError("IK processes exceed CPU threads per GPU worker")
    for name in ("init_candidates", "ik_microbatch_candidates", "refine_candidates_max",
                 "eval_direction_worlds_max"):
        positive(execution["batch_size"][name], name)
    if execution["batch_size"]["ik_microbatch_candidates"] != 1:
        raise ValueError("Each IK job decodes one candidate")
    if execution["batch_size"]["eval_direction_worlds_max"] < 6:
        raise ValueError("Eval capacity must accommodate at least six direction worlds")
    roster_path = Path(objects).resolve(strict=True) if objects else referenced_file(base, config["task"]["objects"])
    roster = json.loads(roster_path.read_text())
    catalog_path = referenced_file(base, assets["objects"])
    catalog = json.loads(catalog_path.read_text())
    def key(item):
        return (item.get("dataset", assets["objects"].get("dataset")), item["object_id"], item["scale_code"])
    inventory = {key(row): row for row in catalog["scenes"]}
    cases = [key(row) for row in roster["cases"]]
    if len(inventory) != len(catalog["scenes"]) or not cases or len(set(cases)) != len(cases):
        raise ValueError("Expected distinct catalog scenes and a nonempty distinct task roster")
    scenes = []
    for case in cases:
        scene = dict(inventory[case])
        scene["dataset"] = case[0]
        scene.setdefault("split", catalog.get("split"))
        if not scene["dataset"] or "/" in scene["dataset"] or scene["dataset"] in (".", ".."):
            raise ValueError("Scene asset and roster require a dataset identity")
        if tabletop:
            from ..tabletop.scenes import bind_poses
            bind_poses(scene, catalog_path.parent)
        elif 'poses' in scene:
            raise ValueError('Stable poses require a Tabletop configuration')
        for field in (('mesh',) if tabletop else ('scene','mesh')):
            scene[field] = str((catalog_path.parent / scene[field]).absolute())
        scenes.append(scene)
    recipe_path = referenced_file(base, assets["native_recipe"])
    recipe = json.loads(recipe_path.read_text())
    for stage in ("refine_config", "eval_config"):
        if recipe[stage]["hand_name"] != "sharpa_v2" or recipe[stage]["physics_profile"] != "native":
            raise ValueError("Expected the native Sharpa v2 recipe")
    if assets["hand"]["id"] != "sharpa_v2_right":
        raise ValueError("Expected a calibrated right Sharpa v2 hand")
    for field, native_field in (("native_asset_root", "asset_root"), ("native_template_dir", "init_tmpl_dir")):
        if (base / assets["hand"][field]).resolve() != Path(recipe["refine_config"][native_field]).resolve():
            raise ValueError(f"Native recipe disagrees with the hand binding: {field}")
    if init == "model_guided":
        for ref in (assets["hand"]["spec"], stages["init"]["checkpoint"]):
            ref["path"] = str((base / ref["path"]).resolve(strict=True))
    config["output"]["directory"] = str((base / config["output"]["directory"]).resolve())
    if mode == quality_protocol:
        expected = dict(physics_dt_s=.004, sample_every_steps=5, seconds_to_mg=.25,
                        limit_mg=16., translation_threshold_m=.02, rotation_threshold_deg=10.,
                        rotation_metric="shortest_rotation", force_axes="fixed_object_xyz",
                        gravity_m_s2=9.8, axis_order=["+X","-X","+Y","-Y","+Z","-Z"])
        if tabletop:
            expected.update(translation_threshold_m=.05,rotation_threshold_deg=15.,force_axes='world_xyz',
                            reference='squeeze_hand_relative',lift_m=.1)
            threshold = stages['eval']['pregrasp_penetration_m']
            if not isinstance(threshold,(float,int)) or not 0 <= threshold < 1:
                raise ValueError('Invalid metric pregrasp penetration threshold')
        if any(stages["eval"].get(k) != value for k, value in expected.items()):
            raise ValueError("Ramp configuration disagrees with its protocol version")
    if len(set(execution["devices"])) != len(execution["devices"]):
        raise ValueError("GPU indices must be distinct")
    positive(execution["scenes_per_group"], "scenes_per_group")
    if "scene_group_limits" in execution:
        for name in ("mesh_source_bytes","geom_slots_times_scenes"):
            positive(execution["scene_group_limits"][name], name)
    if "memory_profile" in execution:
        for name in ("reserve_mib","refine_mib_per_candidate","eval_mib_per_world"):
            positive(execution["memory_profile"][name], name)
    for family in recipe['families']:
        if not (Path(recipe['refine_config']['init_tmpl_dir']) / (family + '.npy')).is_file():
            raise FileNotFoundError(f'Missing shared hand template: {family}')
    if int(stages["refine"]["template_count"]) != len(recipe["families"]):
        raise ValueError("Unexpected native template inventory")
    if init != 'model_guided' or mode != quality_protocol:
        raise ValueError("Floating F1 requires model-guided init and six-axis quality evaluation")
    if execution['scenes_per_group'] != 1:
        raise ValueError("Floating F1 schedules one object and scale per task")
    options = stages['refine']
    r = recipe['refine_config']
    r.update(init_kinematics_only=True, retire_finished_pregrasps=True,
             opening_ramp_steps=options['opening_ramp_steps'], refine_ccd_multiplier=1,
             refine_nccdmax=options['ccd_slots'], refine_small_batch_capacity=0,
             refine_nconmax=4096)
    if (options['ccd_slots'], options['opening_ramp_steps']) != (1024, 15):
        raise ValueError("F1 production requires 1024 CCD slots and a 15-round opening")
    r['op']['grasp']['cdist'] = .001
    r['op']['grasp']['filter']['contact']['thre'] = .002
    r['op']['pregrasp']['cdist'] = .045
    r['op']['pregrasp']['filter']['collision']['ho_thre'] = .04
    recipe['eval_config']['eval_nccdmax'] = 128
    if any(scene.get('split') != 'train' for scene in scenes):
        raise ValueError('F1 production requires train scenes')
    if config['sampling']['directions_per_scene'] * config['sampling']['samples_per_direction'] != 200:
        raise ValueError('F1 production requires 200 candidate IDs per scene')
    return config, scenes, recipe
