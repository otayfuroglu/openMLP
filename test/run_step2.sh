#!/usr/bin/env bash
set -euo pipefail

OPENMLP_DIR="${OPENMLP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${QM_EXECUTABLE_PATH:?Set QM_EXECUTABLE_PATH to your QM backend executable path}"

python "$OPENMLP_DIR/test/run_step2.py" \
  --input "$OPENMLP_DIR/test/MgF2.xyz" \
  --non-eq-output "$OPENMLP_DIR/test/non_eq_geometries.extxyz" \
  --n-structures 30 \
  --scale-min 0.97 \
  --scale-max 1.09 \
  --max-atom-displacement 0.16 \
  --displacement-attempts 200 \
  --qm-calc-type engrad \
  --qm-calculator-type orca \
  --qm-n-core 24 \
  --qm-executable-path "$QM_EXECUTABLE_PATH" \
  --qm-workdir "$OPENMLP_DIR/test"
