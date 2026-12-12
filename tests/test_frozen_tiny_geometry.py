"""A frozen Tiny observation carries geometry only; pose conditions stay independent."""
from pathlib import Path
import tempfile
import unittest

import torch

from DexGrasp.inference.fixed_geometry import FixedGeometry


class FrozenTinyGeometryTests(unittest.TestCase):
    def test_reopen_and_distinguish_inputs(self):
        class Encoder:
            calls = 0
            def forward(self, points, mask):
                self.calls += 1
                return points+mask[...,None]+self.calls,points

        points = torch.randn(4, 8, 3)
        mask = torch.ones_like(points[...,0])
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            encoder = Encoder()
            fill = FixedGeometry(encoder,Path(tmp),prepare=True)
            first = fill(points,mask)
            fill(points.clone(),mask)
            second = fill(points+1,mask)
            self.assertEqual(encoder.calls,2)
            replay = FixedGeometry(encoder,Path(tmp))
            for saved,actual in zip(first,replay(points,mask),strict=True):
                torch.testing.assert_close(saved,actual,rtol=0,atol=0)
            for saved,actual in zip(second,replay(points+1,mask),strict=True):
                torch.testing.assert_close(saved,actual,rtol=0,atol=0)
            self.assertEqual(encoder.calls,2)
            with self.assertRaises(FileNotFoundError):
                replay(points,mask-1)
