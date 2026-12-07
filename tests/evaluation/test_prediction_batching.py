"""Prediction scheduling, denominator and resumable-result contracts."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from DexGrasp.evaluation.prediction_tabletop import evaluate, _tabletop_results


class PredictionBatching(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        hand = self.root/'hand.xml'; hand.write_text('fixture')
        self.request = dict(protocol='tabletop', hand_xml=str(hand), decoded_sha256='a'*64,
            joint_names=list(map(str,range(22))), control_source='test', candidates=[
                dict(sample_index=i//3,candidate_index=i%3,scene=f'scene{i%3}') for i in range(10)])
        self.hosts = []
        def host(path, xml):
            self.hosts.append(path)
            return SimpleNamespace(tabletop_identity=dict(model_sha256=path,scene_sha256=path))
        self.addCleanup(patch.stopall)
        patch('DexGrasp.envs.tabletop.protocol.make_host', side_effect=host).start()
        patch('DexGrasp.evaluation.prediction_tabletop._source_identity', return_value={'source':'hash'}).start()
        patch('DexGrasp.evaluation.prediction_tabletop.candidate_data', side_effect=lambda row,names,host: dict(scene_path=row['scene'])).start()
        self.calls=[]
        def physical(entries, hosts, indices, **kwargs):
            self.calls.append((copy.deepcopy(entries),len(hosts),list(indices)))
            return dict(slide=[dict(candidate_id=e['id'],passes=True) for e in entries],
                combined=[dict(candidate_id=e['id'],passes=int(e['id'])%2==0) for e in entries],
                directions=[dict(candidate_id=e['id'],direction_index=d,passes=True) for e in entries for d in range(6)])
        self.backend=patch('DexGrasp.envs.tabletop.protocol.evaluate',side_effect=physical).start()

    def test_grouped_bounded_and_original_order_with_invalid(self):
        self.request['candidates'][4]['invalid_reason']='IK failed'
        result=evaluate(self.request,scene_batch_size=2,candidate_chunk_size=4)
        self.assertEqual(self.hosts,['scene0','scene1','scene2'])
        self.assertEqual([len(c[0]) for c in self.calls],[4,2,3])
        self.assertLessEqual(max(c[1] for c in self.calls),2)
        self.assertEqual([(r['sample_index'],r['candidate_index']) for r in result['results']],
                         [(r['sample_index'],r['candidate_index']) for r in self.request['candidates']])
        self.assertEqual(result['results'][4]['status'],'invalid_input')
        self.assertEqual(result['candidate_denominator'],10)
        self.assertEqual(result['missing_physics'],1)
        self.assertIsNone(result['physical_success_rate'])
        for i,r in enumerate(result['results']):
            if i!=4:
                self.assertEqual(r['physical_success'],i%2==0)
                self.assertEqual(len(r['metrics']['direction_results']),6)
                self.assertTrue(all(d['candidate_id']==str(i) for d in r['metrics']['direction_results']))

    def test_cache_reuses_only_matching_input_and_rejects_corruption(self):
        cache=self.root/'cache'
        one=evaluate(self.request,checkpoint_dir=cache,candidate_chunk_size=4)
        self.backend.reset_mock()
        two=evaluate(self.request,checkpoint_dir=cache,candidate_chunk_size=4)
        self.backend.assert_not_called()
        self.assertEqual(two['results'],one['results'])
        self.assertEqual(two['runtime']['reused_chunks'],3)
        self.request['control_source']='different'
        evaluate(self.request,checkpoint_dir=cache,candidate_chunk_size=4)
        self.assertEqual(self.backend.call_count,3)
        for path in cache.glob('*.json'):
            path.write_text(path.read_text().replace('"results_sha256": "','"results_sha256": "bad'))
        with self.assertRaisesRegex(ValueError,'checkpoint mismatch'):
            evaluate(self.request,checkpoint_dir=cache,candidate_chunk_size=4)

    def test_errors_remain_missing_and_are_retried(self):
        self.backend.side_effect=RuntimeError('capacity exhausted')
        result=evaluate(self.request,checkpoint_dir=self.root/'cache')
        self.assertEqual(result['counts']['simulation_error'],10)
        self.assertEqual(result['missing_physics'],10)
        self.assertFalse((self.root/'cache').exists())

    def test_isolated_error_is_not_counted_as_physical_failure(self):
        report=dict(slide=[dict(candidate_id='0',passes=False)],directions=[],
                    combined=[dict(candidate_id='0',passes=False)],
                    simulation_errors=[dict(source_name='0',reason='solver')])
        row=_tabletop_results(report,[dict(id='0')])[0]
        self.assertEqual(row['status'],'simulation_error')
        self.assertIsNone(row['physical_success'])

    def test_public_gpu_entry_uses_bounded_replay_and_preserves_selection(self):
        from DexGrasp.evaluation.prediction_eval import evaluate as public_evaluate
        self.request['selection_sha256'] = 'b'*64
        with patch('DexGrasp.evaluation.prediction_tabletop.evaluate', return_value={'fast': True}) as fast:
            self.assertEqual(public_evaluate(self.request, backend='warp'), {'fast': True})
            self.assertEqual(fast.call_args.kwargs['batch_size'], 64)
            self.assertIs(fast.call_args.args[0], self.request)
        result = evaluate(self.request)
        self.assertEqual(result['selection_sha256'], 'b'*64)

    def test_source_change_does_not_reuse_prior_physics(self):
        cache = self.root/'cache'
        evaluate(self.request, checkpoint_dir=cache)
        self.backend.reset_mock()
        with patch('DexGrasp.evaluation.prediction_tabletop._source_identity', return_value={'source':'changed'}):
            result = evaluate(self.request, checkpoint_dir=cache)
        self.assertEqual(result['runtime']['reused_chunks'], 0)
        self.backend.assert_called_once()


if __name__=='__main__':unittest.main()
