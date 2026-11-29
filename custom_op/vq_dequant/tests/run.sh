#!/bin/bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "$SCRIPT_DIR/../../.." && pwd)
cd "$REPO_DIR"
"${VQSMOOTH_PYTHON:-python3}" -m pytest "$SCRIPT_DIR/test_vq_dequant.py" "$@"
