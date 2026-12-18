"""Exercise Warp's actual reference and lift kernels on CPU, without a GPU."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from DexGrasp.envs.dexonomy.physics import warp_grasp, warp_stability_kernels as physics
from DexGrasp.envs.tabletop.warp import WarpBatch


class _Probe:
    """Distinct output at each tick so accidental resets or extra calls are visible."""
    def __init__(self, packed, data):
        self.data = data

    def reset(self, packed):
        self.packed = packed
        self.ticks = []

    def step(self, clock, lengths):
        tick = int(clock.numpy()[0])
        self.ticks.append(tick)
        active = tick < lengths.numpy()
        self.data.ctrl.numpy()[active] += 10 + tick
        self.data.mocap_pos.numpy()[active, 0, 2] += 0.01

    def check(self):
        return tuple(self.ticks)


class GraspGraphTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(wp.ScopedDevice("cpu"))
        self.enterContext(patch.dict(sys.modules, {
            "DexGrasp.envs.closed_loop.gpu": SimpleNamespace(Controller=_Probe),
        }))
        # Warp CPU runs the graph body directly, with the same array bindings.
        self.enterContext(patch.object(warp_grasp, "capture_graph", lambda submit: submit))
        self.enterContext(patch.object(warp_grasp, "launch_graph", lambda submit: submit()))
        self.data = SimpleNamespace(ctrl=wp.zeros((2, 22), dtype=float),
                                    mocap_pos=wp.zeros((2, 1), dtype=wp.vec3),
                                    mocap_quat=wp.zeros((2, 1), dtype=wp.quat))
        self.tracks = (
            wp.array(np.arange(88, dtype=np.float32).reshape((2, 2, 22)), dtype=float),
            wp.zeros((2, 2), dtype=wp.vec3),
            wp.zeros((2, 2), dtype=wp.quat),
        )

    def test_mixed_fc_different_lengths_and_external_clock(self):
        clock = wp.zeros(1, dtype=int)
        lengths = wp.array([2, 1], dtype=int)
        active = wp.zeros(2, dtype=int)
        graph = warp_grasp.GraspGraph("initial", self.data, lengths, tracks=self.tracks, clock=clock)
        graph.launch()
        np.testing.assert_array_equal(self.data.ctrl.numpy()[:, 0], [10, 54])
        self.assertEqual(clock.numpy()[0], 0)
        wp.launch(physics.advance_clock, 1, inputs=[clock])
        graph.launch()
        np.testing.assert_array_equal(self.data.ctrl.numpy()[:, 0], [33, 54])
        self.assertEqual(graph.check(), (0, 1))
        for t, mask in [(100, [1, 1]), (101, [1, 0]), (102, [0, 0])]:
            clock.fill_(t)
            wp.launch(physics.activate_round, 2, inputs=[clock, lengths, active])
            np.testing.assert_array_equal(active.numpy(), mask)
        clock.zero_()
        self.tracks[0].fill_(9.0)
        graph.reset("rebound")
        graph.launch()
        self.assertEqual(graph.controller.packed, "rebound")
        self.assertEqual(graph.check(), (0,))
        np.testing.assert_array_equal(self.data.ctrl.numpy()[:, 0], [19, 19])

    def test_ramp_owns_and_resets_clock(self):
        graph = warp_grasp.GraspGraph(None, self.data, wp.full(2, 2, dtype=int), tracks=self.tracks)
        for _ in range(2):
            graph.launch()
            graph.launch()
            self.assertEqual(graph.check(), (0, 1))
            np.testing.assert_array_equal(self.data.ctrl.numpy()[:, 0], [33, 77])
            graph.reset(None)

    def test_slide_lift_preserves_corrected_anchor_and_joint_order(self):
        batch = WarpBatch.__new__(WarpBatch)
        batch.n, batch.packed, batch.data = 2, None, self.data
        batch._grasp = batch._closing_ticks = batch._lift_anchor = None
        batch.hosts = [SimpleNamespace(_hand_qpos2ctrl_mat=np.eye(22, 28, 6)[::-1])] * 2
        targets = np.tile(np.arange(29, dtype=float), (2, 1))
        targets[:, 3:7] = [1, 0, 0, 0]
        batch.control(targets)
        np.testing.assert_array_equal(self.data.ctrl.numpy()[:, 0], [28, 28])
        batch.begin_grasp(2)
        with self.assertRaises(RuntimeError):
            batch.control(targets, lift=True)
        batch.control(targets)
        batch.control(targets)
        with self.assertRaises(RuntimeError):
            batch.control(targets)
        for dz in (.02, .1):
            lift = targets.copy()
            lift[:, 2] += dz
            batch.control(lift, lift=True)
            expected = lift.copy()
            expected[:, 2] += .01
            expected[:, 7:] += 11
            np.testing.assert_allclose(batch.hold_targets(), expected, atol=1e-6)
        self.assertEqual(batch._grasp.check(), (0, 1))
