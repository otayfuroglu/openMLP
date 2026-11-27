#!/bin/bash
#SBATCH -p barbun
#SBATCH -A <your_account>
#SBATCH -J collect_ccsdt_t1
#SBATCH -N 1
#SBATCH -n 20
#SBATCH --time=02:00:00
#SBATCH --output=slurm/collect_%j.out
#SBATCH --error=slurm/collect_%j.err

set -u
RUN_ROOT=/path/to/runOpenMLP/cycles_run/delta/train_direct_ccsdt
PYTHON=/path/to/conda/envs/nequip/bin/python
DATASET=/path/to/runOpenMLP/cycles_run/delta/direct_mp2_labeled.extxyz

"$PYTHON" "$RUN_ROOT/scripts/collect_ccsdt_energies.py" \
  --dataset "$DATASET" \
  --result-root "$RUN_ROOT/frame_results" \
  --output-extxyz "$RUN_ROOT/direct_ccsdt_energy_labeled.extxyz" \
  --output-csv "$RUN_ROOT/ccsdt_calculation_times.csv" \
  --expected 533
