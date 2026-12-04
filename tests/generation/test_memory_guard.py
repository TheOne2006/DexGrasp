from copy import deepcopy
import unittest

from DexGrasp.data.generation.jobs.resource_memory import evaluate, GIB


class MemoryGuardTest(unittest.TestCase):
    def setUp(self):
        self.sample = dict(epoch=10, limit=64*GIB,current=64*GIB-32399360,telemetry_complete=True,
            stat=dict(file=53*GIB,inactive_file=31961280512,file_mapped=534584448,
                      file_dirty=0,file_writeback=0,shmem=94371840,pgscan=103898497,pgsteal=103864559),
            events=dict(oom=0,oom_kill=0,max=51,high=0),
            pressure=dict(full=dict(avg10=0,total=64220),some=dict(avg10=0,total=64220)))
        self.previous = deepcopy(self.sample)
        self.previous.update(epoch=9,pressure=dict(full=dict(total=0),some=dict(total=0)))
        self.previous['stat'].update(pgscan=103782721,pgsteal=103748783)

    def check(self, **kwargs):
        return evaluate(self.sample,{},self.previous,**kwargs)

    def test_successful_direct_reclaim_spike_with_legacy_config(self):
        result = self.check(policy='clean_inactive_file_v1')
        self.assertIsNone(result['reason'])
        self.assertEqual(result['reclaim_page_delta']['pgsteal'],115776)
        self.assertLess(result['conservative_headroom_bytes'],16*GIB)
        self.assertGreater(result['effective_headroom_bytes'],29*GIB)
        self.assertEqual(result['pressure_streak'],1)

    def test_pressure_and_oom_still_stop(self):
        self.assertEqual(self.check(pressure_streak=2)['reason'],'cgroup_memory_pressure_sustained')
        self.sample['events']['oom_kill']=1
        self.assertEqual(evaluate(self.sample,{'oom_kill':0})['reason'],'cgroup_memory_pressure_oom_event')

    def test_unreclaimable_or_missing_telemetry(self):
        for k in ('file_dirty','file_writeback','shmem','file_mapped'):
            with self.subTest(k=k):
                value=deepcopy(self.sample)
                value['stat'][k]=value['stat']['inactive_file']
                self.assertEqual(evaluate(value,{})['reason'],'cgroup_memory_headroom_unreclaimable')
        self.sample['telemetry_complete']=False
        self.assertEqual(self.check()['clean_cache_credit_bytes'],0)
        self.assertEqual(self.check()['reason'],'cgroup_memory_headroom_unreclaimable')
