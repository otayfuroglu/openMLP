#!/bin/bash
#SBATCH -p barbun
#SBATCH -A <your_account>
#SBATCH -J ccsdt_t1_energy
#SBATCH -N 1
#SBATCH -n 40
#SBATCH --time=72:00:00
#SBATCH --output=slurm/ccsdt_%A_%a.out
#SBATCH --error=slurm/ccsdt_%A_%a.err

set -u
source /etc/profile.d/modules.sh
module load lib/openmpi/5.0.0

RUN_ROOT=/path/to/runOpenMLP/cycles_run/delta/train_direct_ccsdt
PYTHON=/path/to/conda/envs/nequip/bin/python
ORCA=/path/to/orca
DATASET=/path/to/runOpenMLP/cycles_run/delta/direct_mp2_labeled.extxyz

mkdir -p "$RUN_ROOT/slurm" "$RUN_ROOT/calculations" "$RUN_ROOT/frame_results"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  FRAME_TO_RUN=$((SLURM_ARRAY_TASK_ID + ${FRAME_OFFSET:-0}))
else
  FRAME_TO_RUN=${FRAME_INDEX:?FRAME_INDEX or SLURM_ARRAY_TASK_ID must be set}
fi
"$PYTHON" "$RUN_ROOT/scripts/ccsdt_energy_worker.py" \
  --dataset "$DATASET" \
  --work-root "$RUN_ROOT/calculations" \
  --result-root "$RUN_ROOT/frame_results" \
  --index "$FRAME_TO_RUN" \
  --orca "$ORCA" \
  --nprocs 40 \
  --maxcore 7000
