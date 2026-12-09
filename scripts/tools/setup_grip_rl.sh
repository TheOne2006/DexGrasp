#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname "$0")/setup_image_environment.sh" "$@"
