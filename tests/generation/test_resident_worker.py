from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from DexGrasp.data.generation.pool.resident import Resident
from DexGrasp.data.generation.floating.records import atomic_json


class ResidentRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.folder)
        self.slot = Resident()
        self.slot.process = Mock()
        self.slot.channel = Mock()
        self.slot.channel.send_bytes.side_effect = BrokenPipeError
        self.slot.attempt = self.root/'guard'
        self.receipt = self.slot.attempt/'pid-identity.json'
        atomic_json(self.receipt, dict(gpu_uuid='gpu', status='PASS'))
        self.marker = self.root/'active'/'gpu.json'
        self.scene = dict(dataset='train', object_id='test', scale_code='010')
        self.bind(str(self.receipt))

    def bind(self, receipt):
        atomic_json(self.marker, dict(run_identity='id', owner=dict(guard_receipt=receipt)))

    def run_interrupted(self, reason=None):
        atomic_json(self.slot.attempt/'result.json', dict(exit_code=-9, stop_reason=reason))
        self.slot.run_scene({'sampling':{}}, [self.scene], {}, self.root, 'id', 17)

    @patch('DexGrasp.data.generation.pool.resident.launch_workers')
    def test_interrupted_scene_uses_guarded_replay(self, retry):
        self.run_interrupted()
        retry.assert_called_once_with({'sampling':{}}, [self.scene], {}, self.root, 'id', 17)
        self.assertIsNone(self.slot.process)

    @patch('DexGrasp.data.generation.pool.resident.launch_workers')
    def test_foreign_marker_cannot_authorize_replay(self, retry):
        self.bind('some-other-guard')
        with self.assertRaises(RuntimeError):
            self.run_interrupted()
        retry.assert_not_called()

    @patch('DexGrasp.data.generation.pool.resident.launch_workers')
    def test_resource_failure_does_not_restart_worker(self, retry):
        with self.assertRaises(RuntimeError):
            self.run_interrupted('host_resource_headroom')
        retry.assert_not_called()

    def test_change_generation_drains_guard(self):
        self.slot.generation = 'old'
        self.slot.process.wait.return_value = 0
        channel = self.slot.channel
        self.slot.for_generation('old')
        channel.close.assert_not_called()
        self.slot.for_generation('new')
        channel.close.assert_called_once()
        self.assertIsNone(self.slot.process)

    def test_two_scenes_share_initializer_and_hold_transferred_lock(self):
        from concurrent.futures import ThreadPoolExecutor
        import hashlib
        from multiprocessing.connection import Connection
        from multiprocessing.reduction import send_handle
        import os
        import socket
        from threading import Event
        from DexGrasp.data.generation.floating.records import encode
        from DexGrasp.data.generation.floating.run import lock
        from DexGrasp.data.generation.pool.resident import serve

        entered, proceed = Event(), Event()
        models = []
        def produce(config, scenes, recipe, root, identity, owner, initializer):
            models.append(initializer(config))
            entered.set()
            self.assertTrue(proceed.wait(5))

        self.enterContext(patch('DexGrasp.data.generation.floating.run.process_scenes', produce))
        self.enterContext(patch('DexGrasp.data.generation.floating.run.package_identity', return_value='code'))
        model = self.enterContext(patch('DexGrasp.data.generation.floating.init.model_guided.ModelGuidedInit'))
        self.enterContext(patch('DexGrasp.data.generation.floating.worker.clear_device'))
        parent, worker = socket.socketpair()
        channel = Connection(parent.detach())
        fd = worker.detach()
        self.enterContext(patch.dict(os.environ, DEXGRASP_RESIDENT_FD=str(fd)))
        request = dict(config=dict(execution={}), recipe={})
        with ThreadPoolExecutor(1) as executor:
            server = executor.submit(serve, request, {})
            try:
                for i in range(2):
                    root = self.root/str(i)
                    root.mkdir()
                    scene = dict(object_id=str(i))
                    manifest = dict(implementation='code', config=dict(sampling={}), scenes=[scene])
                    identity = hashlib.sha256(encode(manifest)).hexdigest()
                    atomic_json(root/'manifest.json', dict(manifest, identity=identity))
                    with lock(root/'run.lock') as held:
                        channel.send_bytes(encode(dict(identity=identity, root=str(root), sampling={}, scene=scene)))
                        send_handle(channel, held.fileno(), os.getpid())
                    self.assertTrue(entered.wait(5))
                    with self.assertRaises(BlockingIOError):
                        lock(root/'run.lock', True)
                    proceed.set()
                    self.assertTrue(channel.poll(5))
                    self.assertEqual(channel.recv_bytes(), identity.encode())
                    entered.clear()
                    proceed.clear()
                    lock(root/'run.lock', True).close()
            finally:
                proceed.set()
                channel.close()
            server.result()
        self.assertEqual(models, [model.return_value]*2)
        model.assert_called_once()
        model.return_value.close.assert_called_once()
