import tempfile
import unittest
from unittest.mock import patch

from DexGrasp.data.generation.floating.run import lock
from DexGrasp.data.generation.pool.store import Pool
from DexGrasp.data.generation.floating.sampling import samples


class RotationTest(unittest.TestCase):
    def test_claim_resume_and_switch(self):
        with tempfile.TemporaryDirectory() as directory:
            pool = Pool(directory, 'floating')
            scenes = [dict(dataset='train', object_id=i, scale_code='010') for i in ('a','b')]
            sampling = dict(directions_per_scene=200, samples_per_direction=1, directions='uniform_sphere', seed=3)
            first = pool.activate(dict(model=1,sampling=sampling), scenes, {}, 8)
            with pool.claim() as a:
                gen = pool.activate(dict(model=2,sampling=sampling), scenes, {}, 8)
                with pool.claim() as b:
                    self.assertNotEqual(a['scene'], b['scene'])
                    self.assertEqual((a['generation'], b['generation']), (first, gen))
                    with pool.claim() as empty:
                        self.assertIsNone(empty)
                    pool.finish(b, {'status':'partial'})
                with pool.claim() as next_round:
                    self.assertEqual((next_round['round'], next_round['scene']), (2,b['scene']))
                    self.assertNotEqual(list(samples(b['binding'], b['config']['sampling'])),
                                        list(samples(b['binding'], next_round['config']['sampling'])))
                    pool.finish(next_round, {})
            with Pool(directory, 'floating').claim() as recovered:
                self.assertEqual((recovered['scene'],recovered['round'],recovered['config']),
                                 (a['scene'],1,a['config']))
                pool.finish(recovered, {})
            with self.assertRaises(ValueError):
                pool.activate(dict(model=2,sampling=sampling), scenes[:1], {}, 8)

    def test_claim_skips_live_lease_without_probing_its_run_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            pool = Pool(directory, 'floating')
            scenes = [dict(dataset='train', object_id=i, scale_code='010') for i in ('a', 'b')]
            pool.activate(dict(sampling={}), scenes, {}, 8)
            with pool.claim() as owner:
                output = pool.root / 'runs' / str(owner['round']) / owner['scene']
                output.mkdir(parents=True)
                run_lock = output / 'run.lock'
                run_lock.touch()
                with patch('DexGrasp.data.generation.pool.store.lock', wraps=lock) as acquire:
                    with pool.claim() as other:
                        self.assertNotEqual(owner['scene'], other['scene'])
                self.assertNotIn(run_lock, [call.args[0] for call in acquire.call_args_list])

    def test_coordinator_exit_leaves_old_generation_recoverable(self):
        import multiprocessing
        import os
        ctx = multiprocessing.get_context('fork')
        with tempfile.TemporaryDirectory() as directory:
            pool = Pool(directory,'floating')
            scenes = [dict(dataset='train',object_id='x',scale_code='005')]
            first = pool.activate(dict(model='A',sampling={}),scenes,{},4)
            def interrupt():
                with pool.claim() as task:
                    output = pool.root/'runs'/'1'/task['scene']
                    output.mkdir(parents=True)
                    (output/'progress').write_text('candidate-17')
                    os._exit(13)
            proc = ctx.Process(target=interrupt)
            proc.start()
            proc.join(5)
            self.assertEqual(proc.exitcode,13)
            pool.activate(dict(model='B',sampling={}),scenes,{},4)
            output, = (pool.root/'runs'/'1').iterdir()
            # A resident worker keeps the execution lock after the coordinator exits.
            finish_write = ctx.Event()
            def write_last_candidate():
                if not finish_write.wait(10):
                    raise TimeoutError('worker did not receive permission to finish')
                (output/'progress').write_text('candidate-18')

            with lock(output/'run.lock'):
                writer = ctx.Process(target=write_last_candidate)
                writer.start()  # Inherit the open lock descriptor.
            try:
                with pool.claim() as busy:
                    self.assertIsNone(busy)
                # The unsuccessful recovery attempt must release its scene lease.
                with lock(pool.locks / output.name, True):
                    self.assertEqual((output/'progress').read_text(), 'candidate-17')
            finally:
                finish_write.set()
                writer.join(5)
            self.assertEqual(writer.exitcode, 0)
            with pool.claim() as resumed:
                self.assertEqual(resumed['generation'],first)
                self.assertEqual((output/'progress').read_text(),'candidate-18')
                pool.finish(resumed,{})
            with pool.claim() as new:
                self.assertEqual((new['config']['model'],new['round']),('B',2))
