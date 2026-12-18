"""Hardware-independent regressions for the native CPU feedback boundary."""
import hashlib
import os
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from DexGrasp.envs.closed_loop.cpu import Controller
from DexGrasp.envs.sharpa_control import EFFORT, configure_sharpa


def scene():
    names = list(EFFORT)
    bodies = "".join(
        f'<body name="hand-{name}" pos="{.025 * (i + 1)} 0 0">'
        f'<joint name="hand-{name}" range="-.5 .5" armature=".01" damping=".1" axis="0 1 0"/>'
        '<geom type="sphere" size=".01" mass=".01" pos=".005 0 0"/></body>'
        for i, name in enumerate(names)
    )
    drives = "".join(
        f'<position joint="hand-{name}" kp="10" inheritrange="1"/>' for name in names
    )
    xml = (
        '<mujoco><compiler angle="radian"/>'
        '<option timestep=".004" cone="elliptic" gravity="0 0 0"/>'
        '<worldbody><body name="driver" mocap="true"/>'
        '<body name="hand-right_hand_C_MC"><freejoint/>'
        '<geom type="sphere" mass=".5" size=".01"/>' + bodies + '</body>'
        '<body name="obj0" pos="0 0 1"><freejoint/>'
        '<geom type="sphere" size=".01" mass=".1"/></body></worldbody>'
        '<equality><weld body1="driver" body2="hand-right_hand_C_MC"/></equality>'
        f'<actuator>{drives}</actuator></mujoco>'
    )
    model = mj.MjModel.from_xml_string(xml)
    configure_sharpa(model, "hand-")
    return model


def state(data):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    x = np.empty(mj.mj_stateSize(data.model, spec))
    mj.mj_getState(data.model, data, x, spec)
    return x


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.m = scene()
        self.d = mj.MjData(self.m)
        self.start = self.d.qpos[:29].copy()
        self.tags = np.full(self.m.ngeom, 3, np.int32)
        self.tags[-1] = 2

    def controller(self, data=None, **kwargs):
        return Controller(self.m, self.d if data is None else data, self.start, self.tags, .1, **kwargs)

    def test_free_tracking_with_bounds_and_fresh_state(self):
        x = self.start.copy()
        x[0], x[1], x[7] = .1, .009, .09
        ref = x.copy()
        before = state(self.d)
        new = self.controller(ticks=2)
        q = new.step(x)
        self.assertEqual(new.contact_ticks, 0)
        np.testing.assert_array_equal(x, ref)
        np.testing.assert_array_equal(state(self.d), before)
        self.assertAlmostEqual(q[0], .015)
        self.assertAlmostEqual(q[1], .008)
        self.assertAlmostEqual(q[7], .08)
        q[1] = 500  # An application may reuse or modify the returned buffer.
        self.assertLess(new.step(x)[1], .01)
        with self.assertRaises(ValueError):
            new.step(x)
        self.assertAlmostEqual(self.controller().step(x)[1], .008)

    def test_interleaved_worlds_and_no_mutation(self):
        colliding = mj.MjData(self.m)
        colliding.qpos[29:32] = [.030, 0, .019]
        a = self.controller(colliding)
        b = self.controller()
        before = state(colliding)
        ref = self.start.copy()
        ref[7:] = .03
        contact = a.step(ref)
        free = b.step(ref)
        self.assertEqual(a.contact_ticks, 1)
        self.assertEqual(a.rejections, 0)
        self.assertEqual(b.contact_ticks, 0)
        self.assertGreater(np.max(np.abs(contact-free)), 1.e-6)
        np.testing.assert_array_equal(state(colliding), before)
        np.testing.assert_array_equal(contact, self.controller(colliding).step(ref))
        np.testing.assert_array_equal(free, self.controller().step(ref))

    def test_sensor_resize_and_solver_rejection_hold(self):
        self.d.qpos[29:32] = [.030, 0, .019]
        policy = self.controller()
        policy._allocate(0)  # Exercise the lossless resize route.
        expected = self.controller().step(self.start)
        np.testing.assert_array_equal(policy.step(self.start), expected)
        self.assertEqual(policy.contact_ticks, 1)
        fresh = self.controller()
        with patch.object(fresh, "_solve", return_value=None) as solve:
            np.testing.assert_array_equal(fresh.step(self.start), self.start)
            self.assertEqual(solve.call_count, 1)
            self.assertEqual(fresh.rejections, 1)

    def test_entry_is_separate_from_feedback_budget(self):
        policy = self.controller(ticks=1)
        ref = self.start.copy()
        ref[2] = .01
        np.testing.assert_array_equal(policy.entry(ref), ref)
        self.assertEqual(policy.tick, 0)
        policy.step(ref)
        with self.assertRaises(ValueError):
            policy.entry(ref)

    def test_validation_and_finite_targets(self):
        with self.assertRaises(ValueError):
            self.controller().step(np.zeros(28))
        with self.assertRaises(ValueError):
            self.controller().step(np.full(29, np.nan))
        with self.assertRaises(ValueError):
            self.controller(ticks=0)
        with self.assertRaises(ValueError):
            self.controller(body=0)
        self.tags.fill(3)
        with self.assertRaises(ValueError):
            self.controller()

    def test_clutter_schedule_and_cache_identity(self):
        source = Path(__file__).resolve().parents[1] / "scripts/2026-12-13/clutter"
        with patch.object(sys, "path", [str(source), *sys.path]), patch.dict(sys.modules):
            import playback
            poses = np.tile(self.start, (3, 1))
            poses[1:, 7] = [.18, .22]
            commands = []
            for closed in (True, False):
                cmd, plan = playback.command_path(poses, .15, .18, closed_loop=closed)
                self.assertEqual(playback.recorded_closed(plan), closed)
                np.testing.assert_allclose(cmd[plan[:3]], poses)
                commands.append(cmd)
            self.assertEqual(len(commands[0]) + 5, len(commands[1]))
            with patch.dict(os.environ, DEXGRASP_GRASP_CONTROL="closed"):
                playback.require_control({"grasp_control": np.array("closed")})
                with self.assertRaises(ValueError):
                    playback.require_control({})
            with patch.dict(os.environ, DEXGRASP_GRASP_CONTROL="open"):
                playback.require_control({})  # Archives predating the policy tag.
                with self.assertRaises(ValueError):
                    playback.require_control({"grasp_control": "closed"})

    def test_missing_and_legacy_replay_binaries_are_isolated(self):
        source = Path(__file__).resolve().parents[1] / "scripts/2026-12-13/clutter"
        with (patch.object(sys, "path", [str(source), *sys.path]), patch.dict(sys.modules),
              TemporaryDirectory() as tmp):
            import playback
            path = Path(tmp) / "old.so"
            subprocess.run([os.environ.get("CXX", "g++"), "-shared", "-fPIC", "-x", "c++", "-",
                            "-o", path], check=True, input=(
                b'extern "C" int check_version() {return 1;}\n'
                b'extern "C" int screen() {return 0;}\n'
                b'extern "C" int execute() {return 0;}\n'
            ))
            old = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.dict(os.environ, DEXGRASP_GRASP_CONTROL="open"):
                self.assertEqual(playback.native(path).fingerprint, old)
            with patch.dict(os.environ, DEXGRASP_GRASP_CONTROL="closed"):
                automatic = playback.native(path)
                self.assertNotEqual(automatic.fingerprint, old)
                self.assertEqual(automatic.fingerprint, hashlib.sha256(Path(automatic._name).read_bytes()).hexdigest())
                self.assertTrue(hasattr(automatic, "execute_controlled"))
                missing = Path(tmp) / "missing.so"
                self.assertEqual(playback.native(missing)._name, automatic._name)
                self.assertFalse(missing.exists())
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), old)

    def test_clutter_native_callback_coverage_and_errors(self):
        source = Path(__file__).resolve().parents[1] / "scripts/2026-12-13/clutter"
        pkg = Path(mj.__file__).resolve().parent
        with (patch.object(sys, "path", [str(source), *sys.path]), patch.dict(sys.modules),
              TemporaryDirectory() as tmp):
            import playback
            out = Path(tmp) / "replay.so"
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-fPIC", "-shared",
                            "-I" + str(pkg / "include"), source / "replay.cpp", pkg / "libmujoco.so.4.1.0",
                            "-Wl,-rpath," + str(pkg), "-o", out], check=True)
            # Exercise the real callback ABI without any team assets or saved states.
            sim = playback.Replay.__new__(playback.Replay)
            sim.m, sim.d, sim.branch = self.m, self.d, mj.MjData(self.m)
            sim.cls = np.where(self.tags == 3, -2, 1).astype(np.int32)
            sim.obj = self.d.qpos[29:].copy().reshape(1, 7)
            sim.hulls = [np.zeros((1, 3))]
            sim.lib = playback.native(out)
            sim.rim = .1
            args = 0, np.tile(self.start, (3, 1)), .15, .2
            calls = []
            original = Controller._update

            def measure(ctrl, nominal, entry):
                calls.append(entry)
                return original(ctrl, nominal, entry)

            with patch.object(Controller, "_update", measure):
                result = sim.execute(*args, closed_loop=True)
                self.assertEqual(result[0], 5)  # No object near the hand, stop at squeeze.
                self.assertEqual(calls, [True]*15 + [False]*20)
                calls.clear()
                self.assertEqual(sim.execute(*args, closed_loop=False)[0], 5)
                self.assertEqual(calls, [])
            with patch.object(Controller, "entry", side_effect=RuntimeError("sensor fault")):
                with self.assertRaisesRegex(RuntimeError, "sensor fault"):
                    sim.execute(*args, closed_loop=True)
