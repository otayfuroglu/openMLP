#!/usr/bin/env bash
set -euo pipefail

OPENMLP_DIR="${OPENMLP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${QM_EXECUTABLE_PATH:?Set QM_EXECUTABLE_PATH to your QM backend executable path}"
: "${NEQUIP_BIN_DIR:=}"
: "${TRAIN_CUDA_DEVICES:=}"

python "$OPENMLP_DIR/test/run_step3.py" \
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
  --qm-workdir "$OPENMLP_DIR/test" \
  --train-config-template "$OPENMLP_DIR/openmlp/train/full.yaml" \
  --train-config-path "$OPENMLP_DIR/test/full.auto.yaml" \
  --train-workdir "$OPENMLP_DIR/test" \
  --train-val-ratio 0.1 \
  --train-num-models 2 \
  --train-cuda-devices "$TRAIN_CUDA_DEVICES" \
  --nequip-command "nequip-train" \
  --nequip-deploy-command "nequip-deploy" \
  --nequip-bin-dir "$NEQUIP_BIN_DIR"
