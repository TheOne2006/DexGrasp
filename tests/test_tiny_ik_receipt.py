import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from DexGrasp.evaluation import tiny_gpu


class TinyIKReceiptTest(unittest.TestCase):
    def test_unknowns_stay_selected_and_versioned(self):
        for env in ('floating', 'tabletop'):
            with self.subTest(environment=env):
                self.check_environment(env)

    def check_environment(self, env):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            scene = root/'000'/f'{env}.npy'
            scene.parent.mkdir()
            scene.touch()
            names = [f'j{i}' for i in range(22)]
            hand = root/'hand.json'
            hand.write_text(json.dumps({'joint_order': names}))
            native = SimpleNamespace(njnt=22, jnt_qposadr=np.arange(7, 29),
                                     joint=lambda i: SimpleNamespace(name=names[i]))
            host = SimpleNamespace(_model=native, _cfg=SimpleNamespace(hand_prefix=''),
                                   get_active_obj_pose=lambda: np.array([0, 0, 0, 1, 0, 0, 0]))
            args = SimpleNamespace(environment=env, table_half_width=.20, output=root/'out', assets=root, hand=hand, worlds=6)
            plan = dict(object_id=['one'], dirs=np.zeros((1, 36, 3)),
                        pool_seed=np.zeros((1, 36)), tabletop_pose=np.zeros((1, 7)))
            generated = dict(ids=np.array([[0, 1], [0, 2]]), keys=np.zeros((2, 3, 21, 3)))
            stack.enter_context(patch.object(tiny_gpu, 'generate', return_value=generated))
            stack.enter_context(patch('DexGrasp.evaluation.prediction_eval._replay_host', return_value=(host,)))
            physics = stack.enter_context(patch('DexGrasp.evaluation.tiny_physics.evaluate_object',
                                                return_value={'0/1': {}}))
            if env == 'tabletop':
                physics = Mock(return_value={'0/1': {}})
                tabletop = SimpleNamespace(prepare_scene=Mock(return_value=(host, None)),
                                           evaluate_tabletop=physics)
                stack.enter_context(patch.dict('sys.modules', {'DexGrasp.evaluation.tiny_tabletop': tabletop}))
            model = SimpleNamespace(cfg=SimpleNamespace(condition_keys=()))
            cfg = SimpleNamespace(hand=SimpleNamespace(xml_path=''))
            rows = [(np.zeros((3, 29)), np.zeros((3, 4)), True),
                    (np.full((3, 29), np.nan), np.zeros((3, 4)), False)]
            pool = SimpleNamespace(map=lambda *a, **kw: iter(rows))
            signature = dict(schema=f'tiny-{env}-gpu/v2', admission_policy=tiny_gpu.FINITE_CONTROLS)
            tiny_gpu.run_object(args, model, plan, [None], cfg, 0, pool, signature)
            self.assertEqual([x[0] for x in physics.call_args.args[0]], ['0/1'])
            path = args.output/'000'/'results.json'
            original = path.read_bytes()
            result = json.loads(original)
            self.assertEqual(result['ik_unknown'], {'0/2': 'missing_or_nonfinite_controls'})
            self.assertEqual(result['identity']['admission_policy'], tiny_gpu.FINITE_CONTROLS)
            with self.assertRaisesRegex(ValueError, 'different inputs'):
                tiny_gpu.run_object(args, model, plan, [None], cfg, 0, pool, dict(schema=f'tiny-{env}-gpu/v1'))
            self.assertEqual(path.read_bytes(), original)
