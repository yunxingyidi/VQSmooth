#!/usr/bin/env bash
# Compatibility entry; all build logic lives in custom_op/build.sh.
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec bash "$SCRIPT_DIR/../build.sh" vq_dequant "$@"
