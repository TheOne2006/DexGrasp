import tempfile
import unittest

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

    def test_coordinator_exit_leaves_old_generation_recoverable(self):
        import multiprocessing
        import os
        from pathlib import Path
        from DexGrasp.data.generation.floating.run import lock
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
            proc = multiprocessing.get_context('fork').Process(target=interrupt)
            proc.start()
            proc.join(5)
            self.assertEqual(proc.exitcode,13)
            pool.activate(dict(model='B',sampling={}),scenes,{},4)
            output, = (pool.root/'runs'/'1').iterdir()
            with lock(output/'run.lock'):
                with pool.claim() as busy:
                    self.assertIsNone(busy)
            with pool.claim() as resumed:
                self.assertEqual(resumed['generation'],first)
                self.assertEqual((output/'progress').read_text(),'candidate-17')
                pool.finish(resumed,{})
            with pool.claim() as new:
                self.assertEqual((new['config']['model'],new['round']),('B',2))
