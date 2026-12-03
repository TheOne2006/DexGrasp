"""Recovery transactions, without allocating a GPU."""
import multiprocessing
import os

import numpy as np
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from DexGrasp.data.generation.floating import run
from DexGrasp.data.generation.floating.records import atomic_json, scene_path, read_scene
from DexGrasp.data.generation.floating.recovery import Progress, SceneInputError, isolate_batches, pack, unpack


class FloatingRecovery(unittest.TestCase):
    def test_isolate_one_bad_direction_and_keep_siblings(self):
        axes = list(range(6))
        calls, resets, completed, deferred = [], [], [], []

        def execute(batch):
            calls.append(batch)
            if 3 in batch:
                raise OverflowError('capacity')
            return list(batch)

        isolate_batches(axes, 6, execute, lambda exc: str(exc), lambda: resets.append(True),
                        lambda chunk, result: completed.extend(result), lambda axis, why: deferred.append(axis))
        assert sorted(completed) == [0, 1, 2, 4, 5]
        assert deferred == [3]
        assert calls.count([3]) == 2
        assert resets
        with self.assertRaises(OSError):
            isolate_batches([1], 1, lambda _: (_ for _ in ()).throw(OSError('shared volume')),
                            lambda _: None, lambda: None, lambda *args: None, lambda *args: None)


    def test_checkpoint_preserves_exact_replay_input(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        scene = dict(dataset='D', object_id='A', scale_code='008')
        value = dict(contacts=np.arange(18, dtype=np.float32).reshape(3, 6), ids=np.array(['f1','f2']))
        journal = Progress(tmp_path, scene, 'run')
        journal.state['seeds']['candidate'] = pack(value)
        journal.save()
        replayed = unpack(Progress(tmp_path, scene, 'run').state['seeds']['candidate'])
        for k in value:
            assert replayed[k].dtype == value[k].dtype
            assert replayed[k].tobytes() == value[k].tobytes()
        with self.assertRaisesRegex(ValueError, 'Foreign'):
            Progress(tmp_path, scene, 'different-run')


    def test_dead_worker_releases_claim_and_skips_published_scenes(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        from DexGrasp.data.generation.floating import worker
        (tmp_path/'claims').mkdir()
        scenes = [dict(dataset='D', object_id=name, scale_code='008') for name in 'ABC']
        owner = dict(gpu_uuid='mock-gpu')
        cfg = dict(evaluation_source=str(tmp_path))
        calls = tmp_path/'calls'

        def produce(config, scene, recipe, init, root, identity, owner, source):
            with calls.open('a') as stream:
                print(scene['object_id'], file=stream)
            if scene['object_id'] == 'B':
                checkpoint = Progress(root, scene, identity)
                if not checkpoint.path.exists():
                    checkpoint.state['rows']['already-finished'] = {'ok': True}
                    checkpoint.save()
                    os._exit(31)
                assert checkpoint.state['rows'] == {'already-finished': {'ok': True}}
                raise SceneInputError('corrupt scene XML')
            atomic_json(scene_path(root, scene), scene)

        self.enterContext(patch.object(worker, 'produce', produce))
        args = cfg, scenes, {}, tmp_path, 'run', owner
        child = multiprocessing.get_context('fork').Process(target=run.process_scenes, args=args)
        child.start()
        child.join(30)
        assert child.exitcode == 31
        run.process_scenes(*args)
        run.process_scenes(*args)
        assert calls.read_text().splitlines() == list('ABBC')
        assert read_scene(tmp_path, scenes[0]) == scenes[0]
        assert run.quarantine_path(tmp_path, scenes[1]).exists()
        assert not scene_path(tmp_path, scenes[1]).exists()
        assert read_scene(tmp_path, scenes[2]) == scenes[2]
