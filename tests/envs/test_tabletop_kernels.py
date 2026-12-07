"""Exercise the actual Warp contact kernels on CPU, without CUDA or hand assets."""
import unittest
import numpy as np
import warp as wp
from DexGrasp.envs.tabletop import kernels as k


class ContactKernels(unittest.TestCase):
    def test_independent_world_history_margin_and_reinitialization(self):
        with wp.ScopedDevice('cpu'):
            categories = wp.array(np.array([[1, 2, 3]] * 3), dtype=int)
            worlds = wp.array([0, 1, 2], dtype=int)
            geom = wp.array([[0, 1]] * 3, dtype=wp.vec2i)
            nacon = wp.array([3], dtype=int)
            current = wp.zeros((3, 2), dtype=int)
            counts = wp.zeros_like(current)
            near = wp.zeros_like(current)
            minimum = wp.full((3, 2), float('inf'), dtype=float)
            invalid = wp.zeros(1, dtype=int)
            left = wp.zeros(3, dtype=int)
            recontact = wp.zeros(3, dtype=int)
            def record(distances):
                current.zero_()
                wp.launch(k.table_contacts, 3, inputs=[nacon, worlds, geom,
                    wp.array(distances, dtype=float), categories, 0., current, counts, near, minimum, invalid])
                wp.launch(k.table_lifecycle, 3, inputs=[current, left, recontact])
            record([0., 0., 0.])  # Initial support is allowed, exact touch counts.
            record([.01, 0., .01])  # Two different worlds leave support.
            record([-.001, 0., .01])  # Only the first returns.
            record([.01, 0., .01])
            np.testing.assert_array_equal(recontact.numpy(), [1, 0, 0])
            np.testing.assert_array_equal(near.numpy()[:, 0], [2, 0, 3])
            self.assertEqual(invalid.numpy()[0], 0)
            left.zero_(); recontact.zero_()
            record([0., 0., 0.])
            np.testing.assert_array_equal(recontact.numpy(), [0, 0, 0])
