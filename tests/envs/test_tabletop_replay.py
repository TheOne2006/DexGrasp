"""Real MuJoCo contacts and protocol failure gates, without GPU/asset dependency."""
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
from DexGrasp.envs.tabletop.protocol import CpuBatch, STATE, _evaluate, contact_summary


class Host:
    def __init__(self):
        self._model=mujoco.MjModel.from_xml_string('''<mujoco><option gravity="0 0 0"/>
          <worldbody><geom type="plane" size="1 1 .1"/>
            <body name="hand" pos="0 0 .5"><freejoint/><geom type="sphere" size=".02"/></body>
            <body name="object" pos=".3 0 .2"><freejoint/><geom type="sphere" size=".02"/></body>
          </worldbody></mujoco>''')
        self._data=mujoco.MjData(self._model)
        self._obj_init_qpos=np.array([.3,0,.2,1,0,0,0.])
        self.tabletop_categories=np.array([1,3,2])
        self.tabletop_identity={'test':'fixed'}
    def set_ctrl(self,q):pass
    def set_active_obj_ext_fdir(self,f):pass
    def get_active_obj_pose(self):return self._data.qpos[-7:].copy()


class Contacts(unittest.TestCase):
    def test_initial_penetration_and_touch_detected(self):
        host=Host()
        batch=CpuBatch([host],[0],starts=[np.array([0,0,.01,1,0,0,0.])])
        self.assertGreater(batch.initial_contacts(0)[0,1],0)
        self.assertEqual(batch.envs[0]._data.time,0)
        flags,near,_=contact_summary(np.array([1,3]),[[0,1],[1,0]],[0.,.001],0.)
        np.testing.assert_array_equal(flags,[0,1]);np.testing.assert_array_equal(near,[0,1])

    def test_liftoff_then_recontact_is_persistent(self):
        host=Host(); batch=CpuBatch([host],[0],starts=[np.array([0,0,.5,1,0,0,0.])])
        z=np.zeros(2,int); m=np.full(2,np.inf)
        batch._record(0,np.array([1,0]),z,m)
        self.assertFalse(batch.table_recontacts()[0])
        batch._record(0,z,z,m)
        batch._record(0,np.array([1,0]),z,m)
        batch._record(0,z,z,m)
        self.assertTrue(batch.table_recontacts()[0])

    def run_protocol(self, initial_z=.5, batch_class=CpuBatch):
        host=Host();q=np.array([0,0,initial_z,1,0,0,0.])
        plan=dict(lift_start=0,start=q,segments=[],forces=[],target=host._obj_init_qpos,hold_target=q)
        with patch('DexGrasp.envs.tabletop.protocol.slide_plan',return_value=plan), \
             patch('DexGrasp.envs.tabletop.protocol.CpuBatch',batch_class):
            return _evaluate([dict(id='c',data={})],[host],[0],batch_size=4)

    def test_initial_collision_never_steps_and_no_force_branches(self):
        with patch.object(CpuBatch,'step',side_effect=AssertionError('must not step')):
            result=self.run_protocol(initial_z=.01)
        self.assertEqual(result['slide'][0]['reason'],'pregrasp_hand_table_contact')
        self.assertEqual(result['slide'][0]['simulation_steps'],0)
        self.assertEqual(result['counts']['direction_tasks'],0)
        self.assertFalse(result['combined'][0]['passes'])

    def test_hand_contact_during_lift_fails_even_if_pose_passes(self):
        class Touching(CpuBatch):
            def step(self,n,**kw):
                super().step(n,**kw)
                self.flags[:,1]+=1
        report=self.run_protocol(batch_class=Touching)
        self.assertEqual(report['slide'][0]['reason'],'slide_hand_table_contact')
        self.assertEqual(report['counts']['direction_tasks'],0)

    def test_recontact_during_lift_fails_even_if_endpoint_clear(self):
        class Touching(CpuBatch):
            def step(self,n,**kw):
                super().step(n,**kw)
                self.recontact[:]=True
        self.assertEqual(self.run_protocol(batch_class=Touching)['slide'][0]['reason'],'object_table_recontact')

    def test_six_independent_full_states_with_partial_last_batch(self):
        report=self.run_protocol()
        self.assertTrue(report['combined'][0]['passes'])
        self.assertEqual([r['direction_index'] for r in report['directions']],list(range(6)))
        self.assertTrue(all(len(r['pose_checks'])==10 for r in report['directions']))
        self.assertEqual(len({r['start_snapshot_sha256'] for r in report['directions']}),1)
        self.assertEqual(set(report['snapshots']['c']['fields']),set(STATE))


if __name__=='__main__':unittest.main()
