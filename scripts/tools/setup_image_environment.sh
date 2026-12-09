#!/usr/bin/env bash
# Prepare the standalone DexGrasp CPython 3.12 environment on an R570 image.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
runtime="${DEXGRASP_PYTHON:-/opt/dexgrasp/bin/python}"
constraints="$repo/config/envs/environments/dexgrasp-cu12.txt"
if [[ ! -x "$runtime" ]]; then
    python3.12 -m venv "$(dirname "$(dirname "$runtime")")"
fi
"$runtime" -c 'import sys; assert sys.version_info[:2] == (3, 12)'
if ! "$runtime" -c 'from importlib.metadata import version; assert version("torch") == "2.11.0+cu128"' 2>/dev/null; then
    "$runtime" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.11.0+cu128'
fi
if ! "$runtime" - <<'PYTHON'
from importlib.metadata import PackageNotFoundError, version

expected = dict.fromkeys(("mujoco", "mujoco-core", "mujoco-studio", "mujoco-studio-wasm", "mujoco-warp"), "4.1.0")
expected["warp-lang"] = "1.20.0+cu12"
try:
    ready = all(version(name) == required for name, required in expected.items())
except PackageNotFoundError:
    ready = False
raise SystemExit(0 if ready else 1)
PYTHON
then
    "$runtime" -m pip install --require-hashes --no-deps -r "$repo/config/envs/environments/physics-cu12-cp312.lock"
fi
if ! "$runtime" -c 'from importlib.metadata import version; from packaging.version import Version; assert Version(version("setuptools")) >= Version("77.0.3")' 2>/dev/null; then
    "$runtime" -m pip install 'setuptools>=77.0.3,<82'
fi
"$runtime" -m pip install --no-build-isolation -c "$constraints" -e "$repo[envs,eval]"
"$runtime" -m pip check
"$repo/scripts/tools/python.sh" -m DexGrasp.envs.runtime
