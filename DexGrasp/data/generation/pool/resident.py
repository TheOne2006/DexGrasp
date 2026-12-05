"""Keep one guarded GPU process per pool slot. Each request still owns one scene."""
from contextlib import ExitStack
import hashlib
import json
from multiprocessing.connection import Connection
from multiprocessing.reduction import recv_handle, send_handle
import os
from pathlib import Path
import socket
import subprocess

from ..floating.records import atomic_json, encode
from ..floating.run import accounted_for, guard_commands, launch_workers


class Resident:
    def __init__(self):
        self.generation = None
        self.process = None
        self.channel = None
        self.attempt = None

    def for_generation(self, generation):
        if self.generation != generation:
            self.close()
            self.generation = generation
        return self.run_scene

    def start(self, cfg, recipe, root):
        request = dict(config=cfg, recipe=recipe, resident=True, generation=self.generation)
        runtime, (cmd,) = guard_commands(cfg, root, request)
        self.attempt = runtime / 'runs' / cmd[-1]
        parent, worker = socket.socketpair()
        with parent, worker:
            fd = worker.fileno()
            self.process = subprocess.Popen(cmd, pass_fds=(fd,),
                                           env=dict(os.environ, DEXGRASP_RESIDENT_FD=str(fd)))
            self.channel = Connection(parent.detach())

    def disconnect(self):
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            process, self.process = self.process, None
            return process.wait()
        return 0

    def close(self):
        if self.disconnect() != 0:
            raise RuntimeError(f'Resident GPU guard failed: {self.attempt}')

    def run_scene(self, cfg, scenes, recipe, root, identity, run_fd):
        if self.process is None:
            self.start(cfg, recipe, root)
        try:
            self.channel.send_bytes(encode(dict(root=str(root), identity=identity, scene=scenes[0],
                                                sampling=cfg['sampling'])))
            send_handle(self.channel, run_fd, self.process.pid)
            if self.channel.recv_bytes() != identity.encode():
                raise RuntimeError('Resident acknowledged another scene')
        except (EOFError, BrokenPipeError, ConnectionResetError):
            self.disconnect()
            receipt = self.attempt/'result.json'
            failure = json.loads(receipt.read_text()) if receipt.exists() else {}
            pid_receipt = self.attempt/'pid-identity.json'
            owner = json.loads(pid_receipt.read_text()) if pid_receipt.exists() else {}
            marker = root/'active'/(owner.get('gpu_uuid', '')+'.json')
            lease = json.loads(marker.read_text()) if marker.exists() else {}
            owned = (owner.get('status') == 'PASS' and lease.get('run_identity') == identity
                     and lease.get('owner', {}).get('guard_receipt') == str(pid_receipt))
            reason = failure.get('stop_reason')
            interrupted = reason in ('no_progress_timeout', 'runtime_safety_error') or (
                reason is None and (failure.get('exit_code') in (-9, -11, -6) or lease.get('context_failure')))
            if (owner.get('status') == 'PASS' and reason is None
                    and failure.get('exit_code') in (-9, -11, -6) and accounted_for(root, scenes[0])):
                # The coordinator will validate the publication before acknowledging the lease.
                return
            if not (owned and interrupted):
                raise RuntimeError(f'Resident guard stopped; inspect {self.attempt}') from None
            atomic_json(root/'interruptions'/('resident-'+self.attempt.name+'.json'), failure)
            # The guard has reaped the old group. Replay this scene through the
            # ordinary guarded recovery path before starting a fresh resident.
            launch_workers(cfg, scenes, recipe, root, identity, run_fd)


def serve(request, owner):
    from ..floating.init.model_guided import ModelGuidedInit
    from ..floating.run import package_identity, process_scenes
    from ..floating.worker import clear_device

    implementation = package_identity()
    initializer = None
    with ExitStack() as lifetime:
        channel = lifetime.enter_context(Connection(int(os.environ.pop('DEXGRASP_RESIDENT_FD'))))

        def get_initializer(config):
            nonlocal initializer
            if initializer is None:
                initializer = ModelGuidedInit(config)
                lifetime.callback(initializer.close)
            return initializer

        while True:
            try:
                message = json.loads(channel.recv_bytes())
            except EOFError:
                return
            root = Path(message['root'])
            # Keep the run lock live even if the pool coordinator exits mid-scene.
            with os.fdopen(recv_handle(channel), 'a+') as run_lock:
                if not os.path.samestat(os.fstat(run_lock.fileno()), (root/'run.lock').stat()):
                    raise RuntimeError('Mismatched resident scene lock')
                manifest = json.loads((root/'manifest.json').read_text())
                identity = manifest.pop('identity')
                cfg = dict(request['config'], sampling=message['sampling'])
                semantic = {k:v for k,v in cfg.items() if k not in ('execution','output','status')}
                if (identity != message['identity'] or hashlib.sha256(encode(manifest)).hexdigest() != identity
                        or manifest['implementation'] != implementation or manifest['config'] != semantic
                        or manifest['scenes'] != [message['scene']]):
                    raise RuntimeError('Resident scene differs from its run manifest')
                process_scenes(cfg, manifest['scenes'], request['recipe'], root, identity, owner, get_initializer)
                clear_device()
                if cfg['execution'].get('stage_timings'):
                    import torch
                    free, total = torch.cuda.mem_get_info()
                    atomic_json(root/'timings'/'after-cleanup.json', dict(pid=os.getpid(), gpu_used_bytes=total-free))
            channel.send_bytes(identity.encode())
