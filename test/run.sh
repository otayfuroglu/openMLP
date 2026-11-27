#!/usr/bin/env bash
set -euo pipefail

OPENMLP_DIR="${OPENMLP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

python "$OPENMLP_DIR/test/run_step1.py" \
  --input "$OPENMLP_DIR/test/MgF2.xyz" \
  --output "$OPENMLP_DIR/test/non_eq_geometries.extxyz" \
  --n-structures 300 \
  --scale-min 0.97 \
  --scale-max 1.09 \
  --max-atom-displacement 0.16 \
  --displacement-attempts 20000
