"""Entry invoked inside the existing PID bootstrap, with inherited UUID ownership."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    guard = json.loads(Path(sys.argv[1]).read_text())
    receipt = json.loads(Path(os.environ['DEXONOMY_PID_RECEIPT']).read_text())
    ticks = Path('/proc/self/stat').read_text().split(')')[-1].split()[19]
    if (receipt['status'] != 'PASS' or receipt['local_pid'] != os.getpid()
            or receipt['start_ticks'] != ticks or receipt['gpu_uuid'] != os.environ['CUDA_VISIBLE_DEVICES']
            or receipt['gpu_uuid'] != guard['gpu_uuid']):
        raise RuntimeError("Worker does not own the challenged CUDA context")
    key = Path(guard['locks'][0]).resolve(strict=True)
    if key.name != receipt['gpu_uuid']+'.lock':
        raise RuntimeError("UUID coordination lock differs")
    owned = False
    for entry in Path('/proc/self/fd').iterdir():
        if entry.resolve() == key:
            fcntl.flock(int(entry.name), fcntl.LOCK_EX | fcntl.LOCK_NB)
            owned = True
            break
    if not owned:
        raise RuntimeError("Missing inherited coordination lock")
    raw = Path(guard['generation_request']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != guard['generation_request_sha256']:
        raise RuntimeError("Generation request changed after publication")
    request = json.loads(raw)
    config = request['config']
    # Physical-stage receipts already contain IDs and counts. Keep the guard's
    # resource samples, without retaining large experimental per-world debug logs.
    os.environ.pop('DEXONOMY_AUDIT_ROOT', None)
    if config['assets'].get('minkowski_source'):
        sys.path.append(config['assets']['minkowski_source'])
    from DexGrasp.data.generation.floating.run import process_scenes, package_identity
    manifest = json.loads((Path(request['root'])/'manifest.json').read_text())
    from DexGrasp.envs.closed_loop import mode
    if manifest.get('grasp_control', 'open') != mode():
        raise RuntimeError("Grasp execution mode differs from the run manifest")
    if manifest['identity'] != request['identity'] or manifest['implementation'] != package_identity():
        raise RuntimeError("Worker source or request differs from the run manifest")
    owner = {name:receipt[name] for name in ('gpu_uuid','local_pid','host_pid','start_ticks')}
    owner['guard_receipt'] = os.environ['DEXONOMY_PID_RECEIPT']
    process_scenes(config,request['scenes'],request['recipe'],Path(request['root']),request['identity'],owner)


if __name__ == '__main__':
    main()
