#!/usr/bin/env bash

# Usage:
#   source ./env_custom_kernel_strict.sh [npu_device]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEVICE="${1:-npu:0}"

# Keep only the backend selector used by the current weight-quant path.
export VQSMOOTH_WQ_BACKEND=custom

echo "[env] weight-quant custom backend enabled"
echo "[env] device=${DEVICE}"
echo "[env] root=${ROOT_DIR}"
