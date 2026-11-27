#!/usr/bin/env bash
set -euo pipefail

structure=fragments_collection.extxyz
OPENMLP_DIR="${OPENMLP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

: "${BOOTSTRAP_STRUCTURE:=$OPENMLP_DIR/test/$structure}"
: "${RUN_ROOT:=$OPENMLP_DIR/test/cycle_runs_pbed4}"
: "${NEQUIP_BIN_DIR:=$HOME/miniconda3/envs/nequip_old/bin/}"
: "${TRAIN_CUDA_DEVICES:=0,1}"
: "${TRAIN_SLURM_TEMPLATE:=submitBarbuncuda.sh}"
: "${QM_SUBMIT_JOBS:=8}"
: "${QM_MIN_SUCCESS_FRACTION:=1.0}"
: "${SKIP_QM_PREFLIGHT:=0}"
: "${QM_USE_COHESIVE_ENERGY:=1}"

# Orfoz example:
# : "${QM_SLURM_TEMPLATE:=submitOrcaOrfoz.sh}"
# : "${QM_N_CORE:=112}"
# : "${QM_NPROCS:=8}"
# : "${QM_MAXCORE:=2200}"

: "${QM_SLURM_TEMPLATE:=submitOrcaBarbun.sh}"
: "${QM_N_CORE:=40}"
: "${QM_NPROCS:=8}"
: "${QM_MAXCORE:=7200}"

: "${QM_CALCULATE_CHARGES:=0}"
: "${AL_MAX_ATTEMPTS:=300}"
: "${TRAIN_CONFIG_TEMPLATE:=$OPENMLP_DIR/test/full.yaml}"
: "${FINAL_TRAIN_CONFIG_TEMPLATE:=$OPENMLP_DIR/test/final_full.yaml}"

# QM_EXECUTABLE_PATH="/path/to/orca"
: "${QM_EXECUTABLE_PATH:=/path/to/orca}"
: "${QM_SIMPLE_INPUT:=ENGRAD PBE D4 DEF2-TZVP DEF2/J RIJDX MINIPRINT NOPRINTMOS NoKeepInts NOKEEPDENS}"
# : "${QM_SIMPLE_INPUT:=ENGRAD RI-MP2 RIJK DEF2-TZVP DEF2-TZVP/C def2/JK MINIPRINT NOPRINTMOS NoKeepInts NOKEEPDENS}"

python "$OPENMLP_DIR/test/run_step5_cycles.py" \
  --bootstrap-input-structure "$BOOTSTRAP_STRUCTURE" \
  --bootstrap-n-structures 400 \
  --al-input-structure "$OPENMLP_DIR/test/$structure" \
  --cycles 8 \
  --run-root "$RUN_ROOT" \
  --qm-executable-path "$QM_EXECUTABLE_PATH" \
  --qm-simple-input "$QM_SIMPLE_INPUT" \
  --qm-calc-type engrad \
  --qm-calculator-type orca \
  --qm-n-core "$QM_N_CORE" \
  --qm-nprocs "$QM_NPROCS" \
  --qm-maxcore "$QM_MAXCORE" \
  $( [ "$QM_CALCULATE_CHARGES" = "0" ] && echo "--skip-qm-charges" ) \
  $( [ "$QM_USE_COHESIVE_ENERGY" = "1" ] && echo "--qm-use-cohesive-energy" ) \
  --qm-submit-jobs "$QM_SUBMIT_JOBS" \
  --qm-min-success-fraction "$QM_MIN_SUCCESS_FRACTION" \
  --qm-slurm-template "$QM_SLURM_TEMPLATE" \
  $( [ "$SKIP_QM_PREFLIGHT" = "1" ] && echo "--skip-qm-preflight" ) \
  --train-config-template "$TRAIN_CONFIG_TEMPLATE" \
  --final-train-config-template "$FINAL_TRAIN_CONFIG_TEMPLATE" \
  --train-val-ratio 0.25 \
  --train-num-models 2 \
  --train-cuda-devices "$TRAIN_CUDA_DEVICES" \
  --nequip-command "nequip-train --warn-unused" \
  --nequip-deploy-command "nequip-deploy" \
  --nequip-bin-dir "$NEQUIP_BIN_DIR" \
  --train-slurm-template "$TRAIN_SLURM_TEMPLATE" \
  --slurm-poll-seconds 15 \
  --al-md-steps 2000 \
  --al-cycle-temp-start-k 50 \
  --al-cycle-temp-step-k 50 \
  --al-cycle-temp-max-k 400 \
  --al-energy-eval-interval 20 \
  --al-structure-check-interval 20 \
  --al-min-interatomic-distance 0.7 \
  --al-max-distance-scale 2.5 \
  --al-recovery-stride-steps 10 \
  --al-threshold-warmup-steps 500 \
  --al-target-conformers 200 \
  --al-max-attempts "$AL_MAX_ATTEMPTS" \
  --al-device cuda
