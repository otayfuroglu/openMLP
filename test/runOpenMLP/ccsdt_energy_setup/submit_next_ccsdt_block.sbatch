#!/bin/bash
#SBATCH -p barbun
#SBATCH -A <your_account>
#SBATCH -J ccsdt_submit_next
#SBATCH -N 1
#SBATCH -n 20
#SBATCH --time=00:10:00
#SBATCH --output=slurm/controller_%j.out
#SBATCH --error=slurm/controller_%j.err

set -u
RUN_ROOT=/path/to/runOpenMLP/cycles_run/delta/train_direct_ccsdt
cd "$RUN_ROOT" || exit 1

case "${NEXT_STAGE:?NEXT_STAGE must be set}" in
  2) offset=99;  last=97 ;;
  3) offset=197; last=97 ;;
  4) offset=295; last=97 ;;
  5) offset=393; last=97 ;;
  6) offset=491; last=41 ;;
  7)
    collect=$(sbatch --parsable ccsdt_collect.sbatch) || exit 1
    train=$(sbatch --parsable --dependency="afterok:$collect" train/train_energy_only.sbatch) || exit 1
    printf "collector=%s\ntraining=%s\n" "$collect" "$train"
    exit 0
    ;;
  *)
    echo "Unsupported NEXT_STAGE=$NEXT_STAGE" >&2
    exit 2
    ;;
esac

array_job=$(sbatch --parsable --array="0-${last}%4" --export="ALL,FRAME_OFFSET=$offset" ccsdt_array.sbatch) || exit 1
next_stage=$((NEXT_STAGE + 1))
controller=$(sbatch --parsable --dependency="afterok:$array_job" --export="ALL,NEXT_STAGE=$next_stage" submit_next_ccsdt_block.sbatch) || exit 1
printf "stage=%s offset=%s array=%s next_controller=%s\n" "$NEXT_STAGE" "$offset" "$array_job" "$controller"
