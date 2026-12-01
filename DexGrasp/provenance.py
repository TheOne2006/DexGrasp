"""Record source and execution environment identities for reproducible runs."""
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import torch
from DexGrasp.artifacts import sha256


def source_state():
    root = Path(__file__).resolve().parent
    repo = root.parent
    result = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    status = subprocess.run(['git', '-C', str(repo), 'status', '--short'], capture_output=True, text=True)
    scripts = repo / 'scripts'
    files = sorted(root.rglob('*.py')) + sorted(
        path for path in scripts.rglob('*') if path.suffix in {'.py', '.sh', '.patch'}
    )
    origin = json.loads((repo/'source_origin.json').read_text()) if (repo/'source_origin.json').exists() else {}
    return dict(git_commit=result.stdout.strip() if result.returncode == 0 else origin.get('git_commit'),
                git_status=status.stdout.strip() if status.returncode == 0 else origin.get('git_status', ''),
                source_sha256={str(p.relative_to(repo)): sha256(p) for p in files})


def runtime_identity():
    versions = {name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'h5py', 'scipy')}
    versions['torch_cuda'] = torch.version.cuda
    versions['torch_allocator_config'] = os.environ.get('PYTORCH_CUDA_ALLOC_CONF')
    versions['minkowski_extension_sha256'] = None
    if importlib.util.find_spec('MinkowskiEngineBackend') is not None:
        spec = importlib.util.find_spec('MinkowskiEngineBackend._C')
        if spec is not None and spec.origin:
            versions['minkowski_extension_sha256'] = sha256(spec.origin)
    return versions
