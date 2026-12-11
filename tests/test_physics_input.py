import json
import tempfile
import unittest
from pathlib import Path
from DexGrasp.evaluation.physics_input import export_request


class PhysicsExport(unittest.TestCase):
    def test_failed_decode_retained_and_controls_required(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root/'decoded.jsonl'
            row = dict(sample_index=0, candidate_index=0, scene_id='scene', ik_success=False)
            source.write_text(json.dumps(row)+'\n')
            result = export_request(source, root/'request.json', protocol='floating', hand_xml='hand.xml',
                joint_names=[f'j{i}' for i in range(22)], scenes={'scene':'scene.npy'}, controls={}, control_source='explicit-v1', frame_transforms={})
            self.assertEqual(len(result['candidates']), 1)
            self.assertIn('invalid_reason', result['candidates'][0])
            eye = [[1,0,0],[0,1,0],[0,0,1]]
            pose = dict(R=eye, t=[0,0,0], q=[0.]*22)
            row.update(pose, joint_limits_valid=False, reconstruction_error_m=.05)
            source.write_text(json.dumps(row)+'\n')
            transform = dict(world_from_input_R=eye, world_from_input_t=[0,0,0], official_from_decoded_R=eye)
            for env in ('floating', 'tabletop'):
                for complete in (True, False):
                    controls = {(0, 0): dict(pregrasp=pose, squeeze=pose)} if complete else {}
                    result = export_request(source, root/f'{env}-{complete}.json', protocol=env,
                        hand_xml='hand.xml', joint_names=[f'j{i}' for i in range(22)],
                        scenes={'scene':'scene.npy'}, controls=controls, control_source='explicit-v1',
                        frame_transforms={'scene':transform})
                    self.assertEqual('invalid_reason' in result['candidates'][0], not complete)
                    self.assertEqual(result['admission_policy'], 'finite-three-controls/v2')

    def test_three_finite_stages_reach_physics_even_if_fit_and_limits_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            eye = [[1,0,0],[0,1,0],[0,0,1]]
            pose = dict(R=eye, t=[0,0,0], q=[3.0]*22, ik_success=False,
                        joint_limits_valid=False, fit_5mm=False)
            row = dict(sample_index=0, candidate_index=0, scene_id='s', ik_success=False,
                       joint_limits_valid=False, stages={k:pose for k in ('pregrasp','grasp','squeeze')})
            (root/'decoded.jsonl').write_text(json.dumps(row)+'\n')
            transform = dict(world_from_input_R=eye, world_from_input_t=[0,0,0], official_from_decoded_R=eye)
            for env in ('floating', 'tabletop'):
                request = export_request(root/'decoded.jsonl',root/f'{env}.json',protocol=env,
                    hand_xml='hand.xml',joint_names=[f'j{i}' for i in range(22)],
                    scenes={'s':'s.npy'},frame_transforms={'s':transform})
                candidate = request['candidates'][0]
                for stage in row['stages']:
                    self.assertEqual(candidate[stage]['q'],pose['q'])

    def test_duplicate_id_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'input.jsonl'
            row=dict(sample_index=0,candidate_index=0,scene_id='s',ik_success=False)
            source.write_text((json.dumps(row)+'\n')*2)
            with self.assertRaisesRegex(ValueError,'duplicate'):
                export_request(source,root/'out.json',protocol='tabletop',hand_xml='hand.xml',joint_names=[str(i) for i in range(22)],scenes={'s':'s.npy'},controls={},control_source='explicit', frame_transforms={})


class Report(unittest.TestCase):
    def test_unknown_stays_unknown_and_hash_is_checked(self):
        import hashlib
        from DexGrasp.evaluation.physics_report import summarize
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);decoded=root/'decoded';report=root/'report'
            decoded.write_text(json.dumps(dict(sample_index=0,candidate_index=0))+'\n')
            value=dict(schema='dexgrasp-physics-result/v1',decoded_sha256=hashlib.sha256(decoded.read_bytes()).hexdigest(),
                protocol='floating-noslip0/v1',backend='cpu',results=[dict(sample_index=0,candidate_index=0,status='simulation_error',physical_success=None)])
            report.write_text(json.dumps(value));result=summarize(decoded,report)
            self.assertEqual(result['physics_coverage'],0);self.assertIsNone(result['physical_success_rate'])
            decoded.write_text(decoded.read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'match'):summarize(decoded,report)


class Frames(unittest.TestCase):
    def test_nonidentity_object_and_hand_transform(self):
        import numpy as np
        from DexGrasp.geometry.frames import world_hand_pose
        A=np.array([[0,0,1],[0,1,0],[-1,0,0.]])
        W=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        source=np.eye(3);t=np.array([.1,.2,.3])
        out=world_hand_pose(dict(R=source@A,t=t,q=[0]*22),world_from_input_R=W,
            world_from_input_t=[1,2,3],official_from_decoded_R=A)
        np.testing.assert_allclose(out['R'],W)
        np.testing.assert_allclose(out['t'],W@t+[1,2,3])
