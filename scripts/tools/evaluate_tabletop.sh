#!/usr/bin/env bash
# Launch the existing guarded prediction worker configured in the supplied JSON.
set -euo pipefail
scripts_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$scripts_dir/python.sh" -m DexGrasp.data.generation.jobs.run "$@"
