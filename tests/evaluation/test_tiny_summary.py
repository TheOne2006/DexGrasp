import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from DexGrasp.artifacts import sha256
from DexGrasp.evaluation.tiny_summary import summarize


class TinySummaryTest(unittest.TestCase):
    def test_unknown_conditions_and_failed_grasps_keep_their_original_denominators(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root/'000'
        path.mkdir()
        random = np.tile(np.arange(10), (36, 1))
        top = random + 1
        scores = np.zeros((36, 100))
        scores[:, 1:11] = 1
        plan = root/'plan.npz'
        np.savez(plan, object_id=['obj'], random_id=random[None])
        ids = [(c, j) for c in range(36) for j in range(11)]
        valid = [j <= 2 for c, j in ids]
        np.savez(path/'inputs.npz', ids=ids, valid=valid, random=random, top=top, scores=scores)
        rows = {}
        for c in range(36):
            for j, verdict, score in ((0, True, 6.), (1, None, None), (2, False, 12.)):
                rows[f'{c}/{j}'] = dict(fixed=dict(passes=verdict), ramp=dict(score=score))
        report = dict(identity=dict(index=0, object_id='obj', plan=sha256(plan)),
                      inputs_sha256=sha256(path/'inputs.npz'), rows=rows)
        (path/'results.json').write_text(json.dumps(report))
        policies = summarize(root, plan)['policies']
        self.assertEqual(policies['random10']['gsr'], .1)
        self.assertEqual(policies['random10']['osr_at_10'], 1)
        self.assertEqual(policies['random10']['s_median'], 9.)
        self.assertEqual(policies['random10']['s_scorable_fraction'], .2)
        self.assertEqual(policies['cnf10']['unknown_conditions'], 36)
        self.assertEqual(policies['cnf10']['s_median'], 12.)
        self.assertEqual(policies['cnf10']['unknown'], 36)
        self.assertEqual(policies['cnf10']['gsr'], 0)
        for env in ('floating', 'tabletop'):
            report['identity'].update(schema=f'tiny-{env}-gpu/v2', admission_policy='finite-three-controls/v2')
            report['ik_unknown'] = {f'{c}/{j}': 'missing_or_nonfinite_controls' for c,j in ids if j > 2}
            (path/'results.json').write_text(json.dumps(report))
            policies = summarize(root, plan)['policies']
            self.assertEqual(policies['random10']['unknown'], 36*8)
            self.assertEqual(policies['cnf10']['unknown'], 36*9)
            self.assertEqual(policies['random10']['gsr'], .1)
            self.assertEqual(policies['cnf10']['s_median'], 12.)
            del report['ik_unknown']['0/3']
            (path/'results.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'IK unknowns'):
                summarize(root, plan)
        report['ik_unknown']['0/3'] = 'missing_or_nonfinite_controls'
        del rows['0/0']
        (path/'results.json').write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, 'Missing or extra'):
            summarize(root, plan)
