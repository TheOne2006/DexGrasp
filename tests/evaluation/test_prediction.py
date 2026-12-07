import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from DexGrasp.evaluation.prediction_eval import load_request


class Contract(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'input.json'
        pose=dict(R=np.eye(3).tolist(),t=[0,0,0],q=[0]*22)
        self.request=dict(schema='dexgrasp-physics/v1',frame='world',units=dict(length='m',angle='rad'),protocol='floating',hand_pose_frame='official_hand_root',
            joint_names=[str(i) for i in range(22)],hand_xml='hand.xml',decoded_sha256='a'*64,control_source='fixed',
            candidates=[dict(sample_index=0,candidate_index=0,scene='scene.npy',pregrasp=copy.deepcopy(pose),grasp=copy.deepcopy(pose),squeeze=copy.deepcopy(pose))])

    def load(self):
        self.path.write_text(json.dumps(self.request));return load_request(self.path)

    def test_valid_and_relative_paths(self):
        self.assertEqual(self.load()['hand_xml'],str(self.path.parent/'hand.xml'))

    def test_reflection_rejected(self):
        self.request['candidates'][0]['grasp']['R'][0][0]=-1
        with self.assertRaisesRegex(ValueError,'proper rotation'):self.load()

    def test_nonfinite_rejected(self):
        self.request['candidates'][0]['squeeze']['q'][3]=float('nan')
        with self.assertRaisesRegex(ValueError,'nonfinite'):self.load()

    def test_duplicate_ids_rejected(self):
        self.request['candidates']*=2
        with self.assertRaisesRegex(ValueError,'duplicate'):self.load()

    def test_joint_names_rejected(self):
        self.request['joint_names']=['same']*22
        with self.assertRaisesRegex(ValueError,'unique'):self.load()

    def test_failed_decode_is_not_dropped(self):
        self.request['candidates']=[dict(sample_index=0,candidate_index=0,scene='scene.npy',invalid_reason='failed')]
        self.assertEqual(len(self.load()['candidates']),1)

    def test_all_six_failed_direction_reports(self):
        from DexGrasp.envs.dexonomy.stages.eval_force_closure_warp import _metrics_from_checkpoints
        poses=np.tile([1,0,0,1,0,0,0],(6,1))
        result=_metrics_from_checkpoints(np.array([0,0,0,1,0,0,0]),[poses]*10,.05,15)[0]
        self.assertFalse(result['passes']);self.assertEqual(len(result['direction_results']),6)


class NativeTabletopRoute(unittest.TestCase):
    def test_joint_validation_and_per_candidate_errors_use_original_entry(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import mujoco
        from DexGrasp.evaluation.prediction_eval import _evaluate_group

        # A real free-root hand with 22 named, limited joints exercises candidate_data.
        fingers = ''.join(f'<body><joint name="hand:j{i}" range="-1 1"/>'
                          '<geom type="sphere" size=".01"/></body>' for i in range(22))
        model = mujoco.MjModel.from_xml_string('<mujoco><compiler angle="radian"/>'
            '<worldbody><body><freejoint/><geom type="sphere" size=".02"/>'
            + fingers + '</body></worldbody></mujoco>')
        host = SimpleNamespace(_model=model, _cfg=SimpleNamespace(hand_prefix='hand:'))
        pose = dict(R=np.eye(3).tolist(), t=[0, 0, 1], q=[0.]*22)
        rows = [dict(sample_index=2, candidate_index=i, scene='scene',
                     **{stage:copy.deepcopy(pose) for stage in ('pregrasp','grasp','squeeze')})
                for i in range(4)]
        rows[0]['grasp']['q'][0] = 2.
        rows[3]['invalid_reason'] = 'nonfinite decoded stage'
        request = dict(protocol='tabletop', hand_xml='hand.xml', joint_names=[f'j{i}' for i in range(22)])
        calls = []
        def physical(entries, hosts, indices, **options):
            self.assertEqual(len(entries), 1)
            self.assertEqual(options, dict(backend='warp', batch_size=6))
            name = entries[0]['id']; calls.append(name)
            if name == '1':
                raise RuntimeError('recorded simulation error')
            return dict(slide=[dict(candidate_id=name, passes=True)],
                        directions=[dict(candidate_id=name, direction_index=d, passes=True) for d in range(6)],
                        combined=[dict(candidate_id=name, passes=True)], counts=dict(joint_pass=1))
        with patch('DexGrasp.evaluation.prediction_eval._replay_host', return_value=(host, {}, 'model', 'scene')), \
             patch('DexGrasp.envs.tabletop.protocol.evaluate', side_effect=physical), \
             patch('DexGrasp.evaluation.prediction_eval.floating_cpu', side_effect=AssertionError('no CPU fallback')):
            indices, results, hits = _evaluate_group((request, list(enumerate(rows)), 'warp', 6, None, None))
        self.assertEqual(indices, [0, 1, 2, 3])
        self.assertEqual(calls, ['1', '2'])
        self.assertEqual([r['status'] for r in results], ['invalid_input', 'simulation_error', 'success', 'invalid_input'])
        self.assertIn('joint outside model limits', results[0]['reason'])
        self.assertIsNone(results[1]['physical_success'])
        self.assertTrue(results[2]['physical_success'])
        self.assertEqual(len(results[2]['metrics']['direction_results']), 6)
        self.assertEqual([(r['sample_index'], r['candidate_index']) for r in results], [(2, i) for i in range(4)])
