import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from DexGrasp.Evaluation.diversity.h32 import H32Evaluator


class H32RecordTest(unittest.TestCase):
    def test_object_frame_scale_palm_rotation_and_record_order(self):
        with tempfile.TemporaryDirectory() as folder:
            mesh_path = Path(folder) / "target.obj"
            # A triangle on x=1 with a broad interior beneath every palm sample.
            mesh_path.write_text("v 1 -3 -3\nv 1 3 -3\nv 1 0 3\nf 1 2 3\n")
            transform = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
            origin = np.array([0.85, -0.2, 0.25])

            def record(scale_x, sign):
                return SimpleNamespace(mesh_path=mesh_path, scale=(scale_x, 2., 1.),
                    object_translation=origin, object_rotation=transform,
                    root_translation=origin + transform @ np.array([.1, 0., 0.]),
                    root_rotation=transform @ np.diag([sign, sign, 1.]))

            inputs = [record(.2, 1.), record(.3, -1.), record(.2, -1.)]
            result = H32Evaluator().measure_records(inputs)
            np.testing.assert_allclose(result, [.074, .226, .126], rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
