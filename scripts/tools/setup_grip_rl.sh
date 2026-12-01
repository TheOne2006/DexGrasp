#!/usr/bin/env bash
# Kingsoft RTX 5090 image, Python 3.12, R570 driver, CUDA 12 Warp.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
venv="$repo/.venv-rl-warp"
wheel_dir="$repo/.tools/rl-wheels"
wheel="$wheel_dir/warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl"
digest=f95d9581ed12663df272e45a50101b171e143fde1ef7b2433a8bfc9fba096598
base_python=${DEXGRASP_PYTHON:-/opt/isaacsim/bin/python}
base_lib=$("$base_python" -c 'import sysconfig, sys, torch; assert sys.version_info[:2] == (3, 12) and "sm_120" in torch.cuda.get_arch_list(); print(sysconfig.get_path("purelib"))')
mkdir -p "$wheel_dir"
exec 9>"$wheel_dir/setup.lock"
flock 9
if [[ ! -f "$wheel" ]]; then
    curl --fail --location --retry 3 -H 'Accept: application/octet-stream' \
        "https://api.github.com/repos/NVIDIA/warp/releases/assets/699683947?t=$(date +%s)" -o "$wheel.partial"
    echo "$digest  $wheel.partial" | sha256sum -c -
    mv "$wheel.partial" "$wheel"
fi
echo "$digest  $wheel" | sha256sum -c -
if [[ ! -x "$venv/bin/python" ]]; then
    uv venv --python "$base_python" "$venv"
fi
site=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
# Resolve into the private venv even on a repeated install. The fallback path only
# supplies the image's CUDA-enabled PyTorch and its dependencies at runtime.
uv pip install --reinstall-package mujoco-warp --reinstall-package mujoco-core \
    --python "$venv/bin/python" --index-url https://pypi.org/simple \
    "$wheel" mujoco-core==4.0.1 mujoco-warp==4.0.1 numpy==2.3.1
printf '%s\n%s\n' "$repo" "$base_lib" > "$site/rl-image.pth"
"$venv/bin/python" -c 'import mujoco, torch, warp, mujoco_warp; print(mujoco.__version__, warp.__version__, torch.__version__)'
