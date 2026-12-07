import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from DexGrasp.evaluation.prediction_multigpu import partition, plan, check, merge, allocated_gpus


class FourGpu(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        pose=dict(R=np.eye(3).tolist(),t=[0,0,1],q=[0]*22)
        candidates=[dict(sample_index=i,candidate_index=0,scene=f'scene{i%12}',
                         pregrasp=pose,grasp=pose,squeeze=pose) for i in range(120)]
        self.request=dict(schema='dexgrasp-physics/v1',protocol='tabletop',frame='world',
            units=dict(length='m',angle='rad'),hand_pose_frame='official_hand_root',
            hand_xml='hand.xml',joint_names=list(map(str,range(22))),decoded_sha256='a'*64,
            control_source='fixture',candidates=candidates)
        self.path=self.root/'request.json';self.path.write_text(json.dumps(self.request))
        self.sources=patch('DexGrasp.evaluation.prediction_multigpu.sources',return_value={'test.py':'identity'})
        self.sources.start();self.addCleanup(self.sources.stop)

    def test_balances_whole_scenes_without_dropping_failed_decodes(self):
        self.request['candidates'][3]['invalid_reason']='IK failed'
        shards,loads=partition(self.request['candidates'],4)
        self.assertEqual(sorted(sum(shards,[])),list(range(120)))
        scene_ranks={}
        for rank,indices in enumerate(shards):
            for i in indices:scene_ranks.setdefault(self.request['candidates'][i]['scene'],set()).add(rank)
        self.assertTrue(all(len(v)==1 for v in scene_ranks.values()))
        self.assertEqual([len(s) for s in shards],[30]*4)

    def test_plan_check_and_mutation_rejection(self):
        output=self.root/'job';m=plan(self.path,output)
        checked,request=check(output)
        self.assertEqual(checked,m)
        self.assertEqual(m['world_size'],4)
        path=Path(m['assignments'][0]['request'])
        path.write_text(path.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'shard changed'):check(output)

    def test_merge_reordered_rows_and_missing_rank_preserves_denominator(self):
        output=self.root/'job';plan(self.path,output)
        m,request=check(output);reports={}
        for item in m['assignments'][:3]:
            reports[item['rank']]=dict(schema='dexgrasp-physics-result/v1',protocol='tabletop-noslip0/v3',
                backend='warp',decoded_sha256=m['decoded_sha256'],request_sha256=item['request_sha256'],versions={},runtime_sources={'test.py':'identity'},
                results=[dict(sample_index=i,candidate_index=0,status='success',physical_success=True)
                         for i in reversed(item['candidate_indices'])])
        result=merge(m,request,reports)
        self.assertEqual(result['counts']['success'],90)
        self.assertEqual(result['missing_physics'],30)
        self.assertEqual(result['candidate_denominator'],120)
        self.assertIsNone(result['physical_success_rate'])
        self.assertEqual([r['sample_index'] for r in result['results']],list(range(120)))
        reports[0]['results'].append(reports[0]['results'][0])
        with self.assertRaisesRegex(ValueError,'duplicate'):merge(m,request,reports)

    def test_gpu_allocation_respects_visible_devices(self):
        listing='0, GPU-a\n1, GPU-b\n2, GPU-c\n3, GPU-d\n4, GPU-e\n'
        with patch('subprocess.check_output',return_value=listing),patch.dict('os.environ',CUDA_VISIBLE_DEVICES='0,1,2,3'):
            self.assertEqual(allocated_gpus(4),['GPU-a','GPU-b','GPU-c','GPU-d'])
            with self.assertRaises(ValueError):allocated_gpus(8)


if __name__=='__main__':unittest.main()
