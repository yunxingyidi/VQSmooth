#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec python eval_vq.py "$@"
