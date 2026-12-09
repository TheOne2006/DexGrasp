"""Replay three-stage poses with the fc-mocap implementation supplied by DexGraspBench."""

from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
import sys
from pathlib import Path

import numpy as np


def load_backend(checkout):
    """Import the user-specified checkout in a benchmark-only process."""
    source = Path(checkout).resolve() / "src"
    sys.path.insert(0, str(source))
    # Upstream task/__init__ imports its USD viewer and dataset statistics unconditionally.
    # Load the physical evaluator as a package from the same checkout, with no viewer setup.
    if "task" not in sys.modules:
        package = ModuleSpec("task", loader=None, is_package=True)
        package.submodule_search_locations = [str(source / "task")]
        sys.modules["task"] = module_from_spec(package)
    from task.eval_func.fc_mocap import fcMocapEval
    from util.hand_util import MjHO

    class MocapHandModel(MjHO):
        def _add_hand(self, xml_path, mocap_base):
            import mujoco

            super()._add_hand(xml_path, False)
            if mocap_base:
                root_name = f"{self.hand_prefix}world"
                self.spec.body(root_name).add_freejoint(name="hand_freejoint")
                self.spec.worldbody.add_body(name="mocap_body", mocap=True)
                # Match the benchmark’s zero anchor, inferred rest pose and unit torque scale.
                self.spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD,
                                       objtype=mujoco.mjtObj.mjOBJ_BODY,
                                       name1="mocap_body", name2=root_name,
                                       data=[0.0] * 10 + [1.0, 0.0],
                                       solimp=[0.9, 0.95, 0.001, 0.5, 2])

    return fcMocapEval, MocapHandModel


def build_replay(backend, object_dir, scale, density, hand_xml, config, obj_pose):
    """Compile one official simulator per scene and reuse it across candidates."""
    evaluator, model = backend
    replay = evaluator.__new__(evaluator)
    replay.mj_ho = model(
        obj_path=str(object_dir),
        obj_scale=float(scale),
        obj_density=float(density),
        hand_xml_path=str(hand_xml),
        hand_mocap=True,
        exclude_table_contact=None,
        friction_coef=config.task.miu_coef,
        has_floor_z0=False,
    )
    replay.configs = config
    replay.grasp_data = {"obj_pose": np.array(obj_pose, dtype=float)}
    return replay


def evaluate(replay, pre, grasp, squeeze):
    """The upstream evaluator resets each direction, checks penetration, then tests motion."""
    replay.grasp_data.update(pregrasp_qpos=pre, grasp_qpos=grasp, squeeze_qpos=squeeze)
    passed, _, _ = replay._eval_simulate_under_extforce()
    data = replay.mj_ho.data
    return bool(passed and not data.warning.number.any() and np.isfinite(data.qpos).all())


def load_config(checkout):
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "setting": "fc",
            "hand": {"mocap": True},
            "task": OmegaConf.load(Path(checkout) / "config/task/eval.yaml"),
        }
    )


def extra_workspace_backend(factory):
    evaluator, model_cls = factory

    class MoreWorkspace(model_cls):
        def _set_friction(self, friction):
            super()._set_friction(friction)
            # Extra constraint workspace only, with identical solver and physical parameters.
            self.spec.memory = 128 * 1024**2

    return evaluator, MoreWorkspace


def shared_prefix_backend(factory):
    """Branch the six independent trials from one exact post-squeeze MuJoCo state."""
    import mujoco
    from util.rot_util import np_get_delta_qpos

    evaluator, model_cls = factory

    class SharedPrefixEvaluator(evaluator):
        def _simulate_under_extforce_details(self, pre_obj_qpos):
            sim = self.mj_ho
            poses = self.grasp_data
            sim.reset_pose_qpos(poses['pregrasp_qpos'], poses['obj_pose'])
            sim.control_hand_with_interp(poses['pregrasp_qpos'], poses['grasp_qpos'])
            sim.control_hand_with_interp(poses['grasp_qpos'], poses['squeeze_qpos'])
            if not hasattr(self, '_squeezed'):
                self._squeezed = mujoco.MjData(sim.model)
            mujoco.mj_copyData(self._squeezed, sim.model, sim.data)

            limits = self.configs.task.simulation_metrics
            for axis in range(3):
                for sign in (-1, 1):
                    if axis or sign == 1:
                        mujoco.mj_copyData(sim.data, sim.model, self._squeezed)
                    wrench = np.zeros(6)
                    wrench[axis] = sign * 10 * self.configs.task.obj_mass
                    sim.set_ext_force_on_obj(wrench)
                    for _ in range(10):
                        mujoco.mj_step(sim.model, sim.data, nstep=50)
                        shift, angle = np_get_delta_qpos(pre_obj_qpos, sim.get_obj_pose())
                        if not (shift < limits.trans_thre and angle < limits.angle_thre):
                            return

    return SharedPrefixEvaluator, model_cls
