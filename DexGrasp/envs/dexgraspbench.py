"""Replay three-stage poses with the fc-mocap implementation supplied by DexGraspBench."""

from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from functools import cached_property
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
    from util.rot_util import interplote_pose, interplote_qpos
    from DexGrasp.envs.closed_loop import enabled
    from DexGrasp.envs.closed_loop.replay import controller

    class MocapHandModel(MjHO):
        def _add_hand(self, xml_path, mocap_base):
            import mujoco

            if mujoco.mjNEQDATA == 11:
                return super()._add_hand(xml_path, mocap_base)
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

        @cached_property
        def _object_collision_geoms(self):
            return [i for i in range(self.model.ngeom)
                    if "object_collision" in self.model.geom(i).name]

        def get_contact_info(self, hand_qpos, obj_pose, obj_margin=0):
            model = self.model
            geoms = self._object_collision_geoms
            model.geom_margin[geoms] = model.geom_gap[geoms] = obj_margin
            try:
                self.reset_pose_qpos(hand_qpos, obj_pose)
                object_id = model.nbody - 1
                hand_ids = range(0 if self.hand_mocap else 1, object_id - 1)
                hand_object, hand_hand = [], []
                for contact in self.data.contact:
                    first, second = model.geom_bodyid[contact.geom]
                    normal = contact.frame[:3]
                    if first == object_id:
                        first, second, normal = second, first, -normal
                    if first not in hand_ids:
                        continue
                    name = model.body(first).name
                    if second == object_id:
                        records = hand_object
                        name = name.removeprefix(self.hand_prefix)
                    elif second in hand_ids:
                        records = hand_hand
                    else:
                        continue
                    records.append(dict(body1_name=name, body2_name=model.body(second).name,
                                        contact_dist=contact.dist, contact_pos=contact.pos.copy(),
                                        contact_normal=normal.copy()))
                return hand_object, hand_hand
            finally:
                model.geom_margin[geoms] = model.geom_gap[geoms] = 0

        def reset_pose_qpos(self, hand_qpos, obj_pose):
            self._feedback = None
            return super().reset_pose_qpos(hand_qpos, obj_pose)

        def control_hand_with_interp(self, hand_qpos1, hand_qpos2, step_outer=10, step_inner=10,
                                     *, closed_loop=None):
            """Retain the ten 40 ms reference waypoints. Refresh feedback every 20 ms."""
            active = enabled() if closed_loop is None else closed_loop
            if not active or self.model.nu != 22:
                return super().control_hand_with_interp(hand_qpos1, hand_qpos2, step_outer, step_inner)
            if (step_outer, step_inner) != (10, 10):
                raise ValueError("DexGraspBench feedback requires the 400 + 400 ms reference")
            import mujoco
            if self._feedback is None:
                self._feedback = controller(self.model, self.data, hand_qpos1, self.model.nbody - 1,
                                            ticks=40, closed_loop=True)
            poses = interplote_pose(hand_qpos1[:7], hand_qpos2[:7], step_outer)
            joints = interplote_qpos(hand_qpos1[7:], hand_qpos2[7:], step_outer)
            for ref in np.column_stack((poses, joints)):
                for half in range(2):
                    q = self._feedback.step(ref)
                    self.data.mocap_pos[0] = q[:3]
                    self.data.mocap_quat[0] = q[3:7]
                    self.data.ctrl[:] = self._qpos2ctrl(q)
                    if not half:  # keep the benchmark's forward call at each reference update
                        mujoco.mj_forward(self.model, self.data)
                    self.control_hand_step(5)

        def control_hand_step(self, step_inner):
            if self.debug_render is not None or self.debug_viewer is not None:
                return super().control_hand_step(step_inner)
            import mujoco
            mujoco.mj_step(self.model, self.data, nstep=step_inner)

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
    from DexGrasp.envs.sharpa_control import configure_sharpa
    configure_sharpa(replay.mj_ho.model, replay.mj_ho.hand_prefix)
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


def shared_prefix_backend(factory, force_threads=1):
    """Branch the six independent trials from one exact post-squeeze MuJoCo state."""
    import mujoco
    from util.rot_util import np_get_delta_qpos

    evaluator, model_cls = factory
    if not 1 <= force_threads <= 6:
        raise ValueError("force_threads must be in [1, 6]")

    class SharedPrefixEvaluator(evaluator):
        def _simulate_under_extforce_details(self, pre_obj_qpos):
            sim = self.mj_ho
            poses = self.grasp_data
            sim.reset_pose_qpos(poses['pregrasp_qpos'], poses['obj_pose'])
            sim.control_hand_with_interp(poses['pregrasp_qpos'], poses['grasp_qpos'])
            sim.control_hand_with_interp(poses['grasp_qpos'], poses['squeeze_qpos'])
            if force_threads > 1:
                from mujoco.batch import Batch, SimulationError

                if not hasattr(self, '_force_batch'):
                    self._force_batch = Batch(sim.model, 6, force_threads, persistent=True)
                try:
                    self._batched_holds(pre_obj_qpos)
                    return
                except SimulationError:
                    # A speculative direction may be unreachable after an earlier failure.
                    # Reproduce the ordered trials (and their native exception) from sim.data.
                    pass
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

        def _batched_holds(self, pre_obj_qpos):
            sim, batch = self.mj_ho, self._force_batch
            mujoco.mj_getState(sim.model, sim.data, batch.state[0], mujoco.mjtState.mjSTATE_INTEGRATION)
            batch.state[1:] = batch.state[0]
            batch.warning[:, :, 0] = sim.data.warning.lastinfo
            batch.warning[:, :, 1] = sim.data.warning.number
            # The benchmark applies its wrench to the last body and reads the last free joint.
            forces = batch.xfrc_applied[:, -1]
            forces[:] = 0
            for i in range(6):
                forces[i, i // 2] = (-1 if i % 2 == 0 else 1) * 10 * self.configs.task.obj_mass
            limits = self.configs.task.simulation_metrics
            pending, terminal = 6, 5
            for _ in range(10):
                batch.step(ids=range(pending), nstep=50)
                for i in range(pending):
                    shift, angle = np_get_delta_qpos(pre_obj_qpos, batch.qpos[i, -7:])
                    if not (shift < limits.trans_thre and angle < limits.angle_thre):
                        # Freeze this first failed checkpoint. Only earlier directions can supersede it.
                        pending = terminal = i
                        break
                if not pending:
                    break
            batch.get_data(terminal, sim.data)

    return SharedPrefixEvaluator, model_cls
