#!/bin/bash
#SBATCH -p barbun-cuda
#SBATCH -A <your_account>
#SBATCH -J train_direct_ccsdt
#SBATCH -N 1
#SBATCH -n 40
#SBATCH --gres=gpu:2
#SBATCH --exclude=barbun123,barbun124,barbun126,barbun142,barbun143
#SBATCH --time=72:00:00
#SBATCH --output=slurm/train_%j.out
#SBATCH --error=slurm/train_%j.err

set -u
source /etc/profile.d/modules.sh
module load lib/cuda/12.4
module load lib/openmpi/5.0.4

RUN_ROOT=/path/to/runOpenMLP/cycles_run/delta/train_direct_ccsdt
BIN=/path/to/conda/envs/nequip/bin
CONFIG="$RUN_ROOT/train/energy_only_ccsdt.yaml"
MODEL_DIR="$RUN_ROOT/train/results/model_1_seed123/CALF20_CCSDT1_energy_only_m1_seed123"
mkdir -p "$RUN_ROOT/train/train_exec_seed123"
cd "$RUN_ROOT/train/train_exec_seed123"

"$BIN/nequip-train" --warn-unused "$CONFIG" > "$RUN_ROOT/train/train_job_001.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  touch "$RUN_ROOT/train/train_job_001.fail"
  exit "$rc"
fi
touch "$RUN_ROOT/train/train_job_001.ok"
"$BIN/nequip-deploy" build --train-dir "$MODEL_DIR" "$RUN_ROOT/train/deployed_energy_model_seed123.pth" > "$RUN_ROOT/train/nequip_deploy_seed123.log" 2>&1
