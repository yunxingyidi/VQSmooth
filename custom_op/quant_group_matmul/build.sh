#!/usr/bin/env bash
# Compatibility entry for the historical package-only build.
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ "${1:-}" == package ]]; then
    shift
    exec bash "$SCRIPT_DIR/../build.sh" quant_group_matmul --package-only "$@"
fi
exec bash "$SCRIPT_DIR/../build.sh" quant_group_matmul "$@"
