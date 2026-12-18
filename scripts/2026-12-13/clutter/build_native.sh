#!/usr/bin/env bash
set -euo pipefail
SRC=${SRC:-$(cd "$(dirname "$0")" && pwd)}
: "${WORK:?set WORK to the build cache directory}"
bin=${1:-${DEXGRASP_PYTHON:-/opt/dexgrasp/bin/python}}
mkdir -p "$WORK"
pkg="$("$bin" -B -c 'import mujoco,os;assert mujoco.mj_versionString()==mujoco.__version__=="4.1.0";print(os.path.dirname(mujoco.__file__))')"
"${CXX:-g++}" -std=c++17 -O3 -fPIC -Wall -Wextra -shared -I"$pkg/include" "$SRC/replay.cpp" "$pkg/libmujoco.so.4.1.0" -Wl,-rpath,"$pkg" -o "$WORK/replay.so.new"
mv "$WORK/replay.so.new" "$WORK/replay.so"
