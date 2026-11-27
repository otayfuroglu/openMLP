#!/usr/bin/env bash
set -euo pipefail

OPENMLP_DIR="${OPENMLP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

: "${RUN_ROOT:=$OPENMLP_DIR/test/cycle_runs_pbed4}"

# General input modes:
# 1) Provided low-level dataset: set DELTA_LOW_LEVEL_EXTXYZ=/path/to/low_level.extxyz
# 2) Existing OpenMLP run: leave DELTA_LOW_LEVEL_EXTXYZ empty and keep RUN_ROOT pointing to a completed run
# 3) From scratch: set DELTA_FROM_SCRATCH=1 to run step 5 first, then prepare delta labels
: "${DELTA_LOW_LEVEL_EXTXYZ:=}"
: "${DELTA_FROM_SCRATCH:=0}"
: "${DELTA_FORCE_STEP5:=0}"

: "${DELTA_READY_LOW_LEVEL_EXTXYZ:=$RUN_ROOT/delta/delta_ready_low_level.extxyz}"
: "${DELTA_HIGH_LEVEL_EXTXYZ:=}"
: "${DELTA_OUTPUT_EXTXYZ:=$RUN_ROOT/delta/delta_labeled.extxyz}"
: "${DELTA_STRICT_LABEL_MATCH:=1}"
: "${DELTA_OVERWRITE_LOW_LABELS:=0}"

if [ -z "$DELTA_LOW_LEVEL_EXTXYZ" ] && [ "$DELTA_FROM_SCRATCH" = "1" ]; then
  if [ ! -f "$RUN_ROOT/cycle_report.json" ] || [ "$DELTA_FORCE_STEP5" = "1" ]; then
    echo "Running low-level OpenMLP workflow first: RUN_ROOT=$RUN_ROOT"
    RUN_ROOT="$RUN_ROOT" bash "$OPENMLP_DIR/test/run_step5_cycles.sh"
  else
    echo "Using existing low-level OpenMLP run: $RUN_ROOT/cycle_report.json"
    echo "Set DELTA_FORCE_STEP5=1 to run/resume step 5 before delta preparation."
  fi
fi

cmd=(python "$OPENMLP_DIR/test/run_step6_delta_learning.py")

if [ -n "$DELTA_LOW_LEVEL_EXTXYZ" ]; then
  cmd+=(--low-level-extxyz "$DELTA_LOW_LEVEL_EXTXYZ")
else
  if [ ! -f "$RUN_ROOT/cycle_report.json" ]; then
    echo "ERROR: No DELTA_LOW_LEVEL_EXTXYZ was provided and no cycle_report.json exists in RUN_ROOT=$RUN_ROOT" >&2
    echo "Provide DELTA_LOW_LEVEL_EXTXYZ, point RUN_ROOT to a completed OpenMLP run, or set DELTA_FROM_SCRATCH=1." >&2
    exit 2
  fi
  cmd+=(--run-root "$RUN_ROOT")
fi

cmd+=(--output-low-level-extxyz "$DELTA_READY_LOW_LEVEL_EXTXYZ")

if [ "$DELTA_OVERWRITE_LOW_LABELS" = "1" ]; then
  cmd+=(--overwrite-low-labels)
fi

if [ -n "$DELTA_HIGH_LEVEL_EXTXYZ" ]; then
  cmd+=(--high-level-extxyz "$DELTA_HIGH_LEVEL_EXTXYZ")
  cmd+=(--delta-output-extxyz "$DELTA_OUTPUT_EXTXYZ")
  if [ "$DELTA_STRICT_LABEL_MATCH" = "1" ]; then
    cmd+=(--strict-label-match)
  fi
fi

"${cmd[@]}"
