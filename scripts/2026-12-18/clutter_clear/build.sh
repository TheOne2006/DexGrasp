#!/usr/bin/env bash
# Usage: build.sh PYTHON LEGACY_CLUTTER_SOURCE OUTPUT_DIRECTORY
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
python=$1
legacy=$(cd "$2" && pwd)
mkdir -p "$3"
out=$(cd "$3" && pwd)
printf '%s  %s\n' \
  c6c99972f2a8a4579b72773968e06cafd37a76747c9f89238ee6465722caac82 "$legacy/replay_c.cpp" \
  31e679915d40f4f81bd7d89dad90c0e1c295d2093438cb8d6b220896c8d89f3f "$legacy/torque_audit.h" | sha256sum -c -
pkg=$("$python" -c 'from pathlib import Path; import mujoco; assert mujoco.__version__=="4.1.0"; print(Path(mujoco.__file__).parent)')
"$python" "$here/build_prefix.py" "$legacy/replay_c.cpp" "$out/old_lift.inc"
g++ -std=c++17 -O3 -Wall -Wextra -fPIC -shared -I"$legacy" -I"$out" -I"$pkg/include" "$here/clear_kernel.cpp" "$pkg/libmujoco.so.4.1.0" -Wl,-rpath,"$pkg" -o "$out/clear_kernel.so.partial"
mv "$out/clear_kernel.so.partial" "$out/clear_kernel.so"
g++ -std=c++17 -O3 -Wall -Wextra -fPIC -shared -I"$legacy" -I"$pkg/include" "$legacy/replay_c.cpp" "$pkg/libmujoco.so.4.1.0" -Wl,-rpath,"$pkg" -o "$out/replay.so.partial"
mv "$out/replay.so.partial" "$out/replay.so"
g++ -std=c++17 -O3 -fPIC -shared "$here/../../2026-12-13/clutter/projection.cpp" -o "$out/projection27.so.partial"
mv "$out/projection27.so.partial" "$out/projection27.so"
