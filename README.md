# openMLP

Step 1 (no LLM): generate non-equilibrium geometries from a starting molecule
using a minimal `LangGraph` workflow.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install langgraph ase numpy
pip install tqdm
pip install pyyaml
# install nequip from your environment recipe (pip/conda)
```

## Run step 1

```bash
bash test/run.sh
```

Or run directly:

```bash
python test/run_step1.py \
  --input test/MgF2.xyz \
  --output test/non_eq_geometries.extxyz \
  --n-structures 50 \
  --scale-min 0.97 \
  --scale-max 1.09 \
  --max-atom-displacement 0.16 \
  --displacement-attempts 200
```

## Notes

- `run_step1.py` executes a one-node LangGraph app (`generate_non_equilibrium`).
- Generation logic is adapted from `getNonEquGeom.py`:
  scale sweep in `[scale-min, scale-max)` plus bounded random atomic displacement.
- Input can contain one or multiple structures (multi-frame extxyz supported).
- If input contains labels in header (`atoms.info["label"]`), generated structure labels keep those
  names as base and append indices.
- Output is a single `extxyz` trajectory containing generated non-equilibrium geometries from all inputs.
- This is deterministic orchestration with no LLM/API usage.

## Run step 2 (integrated QM)

Step 2 uses your existing code in `openmlp/qm_calc/runCalculateGeomWithQM.py` through a
LangGraph node (`run_qm`) after non-equilibrium generation.

Set ORCA path and run:

```bash
export QM_EXECUTABLE_PATH=/path/to/orca
bash test/run_step2.sh
```

Or directly:

```bash
python test/run_step2.py \
  --input test/MgF2.xyz \
  --non-eq-output test/non_eq_geometries.extxyz \
  --n-structures 30 \
  --qm-calc-type engrad \
  --qm-calculator-type orca \
  --qm-n-core 24 \
  --qm-executable-path /path/to/orca \
  --qm-workdir test
```

## Run step 3 (QM + NequIP training)

Step 3 extends the workflow with NequIP training using `openmlp/train/full.yaml`
as template. It automatically updates:

- `dataset_file_name` -> QM output extxyz path
- `n_train` and `n_val` -> computed from dataset size and `train_val_ratio`
- trains an ensemble of 2 independent models by changing only `seed`
- deploys each trained model using `nequip-deploy build`

Run:

```bash
export QM_EXECUTABLE_PATH=/path/to/orca
bash test/run_step3.sh
```

Optional GPU split for parallel models:

```bash
export TRAIN_CUDA_DEVICES=0,1
```

This writes seed-specific auto configs such as `test/full.auto.seed123.yaml`.

Ensemble behavior:

- default seeds are derived from template `seed` (e.g. `123`, `124`)
- override explicitly with `--train-model-seeds 123,456`
- if `nequip-train` and `nequip-deploy` are in a custom env path, pass
  `--nequip-bin-dir /path/to/bin` (or export `NEQUIP_BIN_DIR` for `test/run_step3.sh`)

Config-only dry run (no NequIP training):

```bash
python test/run_step3.py \
  --qm-executable-path /path/to/orca \
  --no-train-run
```

Train-only mode (skip non-equ + QM, train and deploy from existing extxyz):

```bash
python test/run_step3.py \
  --train-only \
  --train-dataset-extxyz test/MgF2.extxyz \
  --nequip-bin-dir /path/to/nequip/bin
```

## Run step 4 (active learning MD)

Step 4 runs NVT MD with `nnp1` (ASE), evaluates uncertainty
`|E_nnp1 - E_nnp2|` every fixed interval, and selects conformers online.

Selection policy:

- accumulate uncertainties during warmup window (for example first 500 MD steps)
- set threshold = average warmup uncertainty
- after warmup, select frames where uncertainty >= threshold
- stop MD early when selected conformers reaches user target
- every structure-check interval, terminate early if:
  collapse (`min distance < min-interatomic-distance`) or
  explosion (`max distance > initial_max_distance * max-distance-scale`)
- initial bonds are inferred from covalent radii and checked during MD;
  frames are rejected/terminated if those bonds stretch too much, with stricter
  default limits for bonds involving H (`h-bond-break-scale`)
- if terminated early, fallback sampling selects correlated stable frames from
  the smooth pre-failure trajectory every `recovery-stride-steps` (default `10`)
  to continue preparing DFT candidates

Multi-molecule behavior:

- AL input can be a multi-frame extxyz.
- AL target conformers are split across molecules by dividing `--target-conformers`
  among input molecules (remainder distributed to first molecules).
- selected AL frames from all molecules are written into one output extxyz file.

Run:

```bash
export NNP1_MODEL=/path/to/deployed_model_seed123.pth
export NNP2_MODEL=/path/to/deployed_model_seed124.pth
bash test/run_step4.sh
```

Direct command:

```bash
python test/run_step4.py \
  --input-structure test/MgF2.xyz \
  --model1-path /path/to/deployed_model_seed123.pth \
  --model2-path /path/to/deployed_model_seed124.pth \
  --output-extxyz test/al_selected_non_eq_geoms.extxyz \
  --md-steps 5000 \
  --energy-eval-interval 20 \
  --threshold-warmup-steps 500 \
  --target-conformers 50
```

## Run step 5 (iterative AL cycles)

Step 5 repeats this loop:

0. before fresh bootstrap, run QM preflight on the starting structures
   and verify QM success plus prepared `initial_*.gbw` files
1. train/deploy 2 NNP models on current dataset
2. run AL MD and select uncertain conformers
3. run QM on selected conformers
4. merge new QM-labeled structures into enriched dataset
5. run one final training stage on the final enriched dataset (no AL/QM in this final stage)

Multi-molecule workflow behavior in step 5:

- bootstrap non-equ generation uses every molecule in the bootstrap input extxyz
  and writes all generated non-equ geometries into one file.
- before bootstrap, QM preflight uses the starting extxyz directly when labels exist.
- if any starting structure is missing `label`, preflight writes a labeled helper extxyz
  under `workdir/preflight_qm/` with the same input basename and fallback labels from the input filename.
- QM is run once on that combined file, producing one combined training dataset.
- AL uses the multi-molecule AL input and splits `--al-target-conformers`
  per molecule as described above.
- selected AL structures are merged into one extxyz for QM and enrichment.

AL temperature schedule per cycle is supported:

- `T(cycle) = min(T_start + (cycle-1) * T_step, T_max)`
- example: `T_start=100`, `T_step=50`, `T_max=500`
- AL retry behavior: if one AL run does not reach `--al-target-conformers`, it reruns MD
  with incremented RNG seed until target is reached (up to `--al-max-attempts`).

Current HPC behavior in `run-hpc`-merged `main`:

- if `--train-slurm-template` is set, one Slurm submission runs
  train(nnp1+nnp2) + deploy + AL in the same job
- nnp1 and nnp2 training are launched in parallel inside that single job
- if `--qm-slurm-template` is set, QM is submitted via Slurm
- fresh bootstrap first runs QM preflight via the QM Slurm template using `--qm-submit-jobs`.
- Preflight always disables `qm.validation`; bootstrap, cycle, and high-level QM
  retain their configured validation. Preflight still checks calculation success
  and the required starting GBW files.

Recommended YAML workflow:

```bash
python run_openmlp.py --config configs/openmlp_config.yaml
```

To use another YAML file:

```bash
python run_openmlp.py --config /path/to/openmlp_config.yaml
```

If running from outside the OpenMLP repository, call the full path:

```bash
python /path/to/openMLP/run_openmlp.py --config /path/to/openmlp_config.yaml
```

Minimal HPC run script example:

```bash
#!/usr/bin/env bash
set -euo pipefail

export OPENMLP_DIR=/path/to/openMLP
export OPENMLP_CONFIG=/path/to/openmlp_config.yaml

python "$OPENMLP_DIR/run_openmlp.py" --config "$OPENMLP_CONFIG"
```

The YAML runner controls the main OpenMLP workflow and optional delta-learning
preparation from one config file. It also copies the used YAML to:

```text
run.root/openmlp_config.used.yaml
```

The runner decides automatically:

- if `delta_learning.low_level_extxyz` is set, use that low-level dataset directly
- otherwise, if `run.root/cycle_report.json` exists, resume/check that run
- otherwise, start the main OpenMLP workflow from scratch

The main YAML sections are:

- `run`: run root, resume behavior, cycle count, and preflight skip flag
- `structure`: starting structure/extxyz
- `bootstrap`: initial non-equilibrium geometry generation
- `qm`: QM backend, level, resources, and QM Slurm template
- `train`: NequIP/final-train settings and training Slurm template
- `slurm`: shared Slurm polling settings
- `active_learning`: MD and AL selection controls
- `delta_learning`: optional delta-learning preparation/building, data subset selection, and high-level QM settings

The lower-level `test/run_step*.py` scripts remain available as compatibility
wrappers for debugging or one-off runs. The production workflow code lives in the
`openmlp` package, so `run_openmlp.py` does not depend on `test/run_step5_cycles.py`.

Run 5 cycles directly:

```bash
export QM_EXECUTABLE_PATH=/path/to/orca
export BOOTSTRAP_STRUCTURE=/path/to/MgF2.xyz
export NEQUIP_BIN_DIR=/path/to/nequip/bin
export TRAIN_CUDA_DEVICES=0,1
export FINAL_TRAIN_CONFIG_TEMPLATE=/path/to/final_full.yaml
export QM_SLURM_TEMPLATE=/path/to/qm_submit_template.sh
export TRAIN_SLURM_TEMPLATE=/path/to/compute_submit_template.sh
export QM_SUBMIT_JOBS=8
export QM_SIMPLE_INPUT="ENGRAD PBE D4 DEF2-TZVP DEF2/J RIJDX MINIPRINT NOPRINTMOS NoKeepInts NOKEEPDENS CHELPG AIM"
bash test/run_step5_cycles.sh
```

Direct command:

```bash
python test/run_step5_cycles.py \
  --bootstrap-input-structure /path/to/MgF2.xyz \
  --bootstrap-n-structures 50 \
  --al-input-structure test/MgF2.xyz \
  --cycles 5 \
  --workdir test/cycle_runs \
  --qm-executable-path /path/to/orca \
  --qm-simple-input "ENGRAD PBE D4 DEF2-TZVP DEF2/J RIJDX MINIPRINT NOPRINTMOS NoKeepInts NOKEEPDENS CHELPG AIM" \
  --qm-slurm-template /path/to/qm_submit_template.sh \
  --qm-submit-jobs 8 \
  --qm-min-success-fraction 1.0 \
  --train-slurm-template /path/to/compute_submit_template.sh \
  --final-train-config-template /path/to/final_full.yaml \
  --nequip-bin-dir /path/to/nequip/bin \
  --al-cycle-temp-start-k 100 \
  --al-cycle-temp-step-k 50 \
  --al-cycle-temp-max-k 500 \
  --al-target-conformers 50
```

Optional AL retry cap:

```bash
python test/run_step5_cycles.py \
  ... \
  --al-target-conformers 50 \
  --al-max-attempts 200
```

Final-train-only controls:

- `--final-train-config-template` is required unless `--skip-final-train` is set.
- final train uses the final dataset after all cycles and runs training/deploy only.
- final train always runs a single model.
- final-train resume state is stored in `workdir/final_train/final_train_state.json`.

Optional cohesive energy mode (after QM, before training):

```bash
python test/run_step5_cycles.py \
  ... \
  --qm-use-cohesive-energy
```

When enabled, OpenMLP replaces the QM total energy with total cohesive energy:
`E_total - sum(atomic_self_energies)`.

By default, OpenMLP detects all element types in the QM extxyz output and calculates
isolated atomic self energies with the same ORCA settings used for the molecular QM
step. Results are cached in `workdir/atomic_self_energies/atomic_self_energies.json`
and reused in later cycles.

Optional override:

```bash
python test/run_step5_cycles.py \
  ... \
  --qm-use-cohesive-energy \
  --qm-symbols-selfenergy-pair '{"Mg": -5443.727367053916, "F": -2718.123456789}'
```

`--qm-symbols-selfenergy-pair` accepts either a JSON string or a JSON file path. It
can provide all atomic self energies, or only selected elements; missing elements
are still calculated automatically.

Delta-learning dataset preparation:

```bash
python test/run_step6_delta_learning.py \
  --low-level-extxyz /path/to/low_level_labeled.extxyz \
  --output-low-level-extxyz /path/to/delta_ready_low_level.extxyz
```

If you started from scratch with the normal OpenMLP cycle workflow, step 6 can
read the final low-level dataset directly from the completed run root:

```bash
python test/run_step6_delta_learning.py \
  --run-root /path/to/openmlp_run
```

The shell wrapper uses the same run root style as step 5:

```bash
export RUN_ROOT=/path/to/openmlp_run
bash test/run_step6_delta_learning.sh
```

To start from scratch, run the main OpenMLP workflow first and then prepare
the delta-ready low-level dataset:

```bash
export RUN_ROOT=/path/to/openmlp_run
export DELTA_FROM_SCRATCH=1
bash test/run_step6_delta_learning.sh
```

Optional wrapper variables:

- `DELTA_LOW_LEVEL_EXTXYZ`: use this low-level dataset instead of reading `final_dataset` from `RUN_ROOT/cycle_report.json`.
- `DELTA_FROM_SCRATCH=1`: run `test/run_step5_cycles.sh` first when no low-level dataset is provided.
- `DELTA_FORCE_STEP5=1`: force step 5 to run/resume even if `RUN_ROOT/cycle_report.json` already exists.
- `DELTA_READY_LOW_LEVEL_EXTXYZ`: output prepared low-level file. Default: `$RUN_ROOT/delta/delta_ready_low_level.extxyz`.
- `DELTA_HIGH_LEVEL_EXTXYZ`: optional high-level labeled extxyz for building delta labels.
- `DELTA_OUTPUT_EXTXYZ`: output delta-labeled extxyz. Default: `$RUN_ROOT/delta/delta_labeled.extxyz`.
- `DELTA_STRICT_LABEL_MATCH=1`: require low/high structures to match by unique `label`.
- `DELTA_OVERWRITE_LOW_LABELS=1`: overwrite existing `low_energy/low_forces` from ordinary `energy/forces`.

If the low-level file already contains `low_energy` and `low_forces`, OpenMLP keeps
them. Otherwise it copies ordinary `energy` and `forces` into `low_energy` and
`low_forces`. The original labels are preserved, so the prepared file can still be
used as a normal low-level dataset.

When high-level QM labels are available, build the delta dataset:

```bash
python test/run_step6_delta_learning.py \
  --low-level-extxyz /path/to/low_level_labeled.extxyz \
  --output-low-level-extxyz /path/to/delta_ready_low_level.extxyz \
  --high-level-extxyz /path/to/high_level_labeled.extxyz \
  --delta-output-extxyz /path/to/delta_labeled.extxyz \
  --strict-label-match
```

This writes explicit labels:

- `low_energy`, `low_forces`
- `high_energy`, `high_forces`
- `delta_energy = high_energy - low_energy`
- `delta_forces = high_forces - low_forces`

The output also sets the standard extxyz training `energy`/`forces` to the delta
target, so it can be used directly with a NequIP delta-training config.

With the YAML runner, high-level labels can also be generated automatically for
delta learning:

```yaml
delta_learning:
  enabled: true
  low_level_extxyz: ""
  high_level_extxyz: ""   # if set, this existing file is used instead of running high-level QM

  high_level_qm:
    executable_path: /path/to/orca
    simple_input: "ENGRAD RI-MP2 RIJK DEF2-TZVP DEF2-TZVP/C def2/JK MINIPRINT NOPRINTMOS NoKeepInts NOKEEPDENS"
    calc_type: engrad
    calculator_type: orca
    n_core: 40
    nprocs: 8
    maxcore: 7200
    calculate_charges: false
    submit_jobs: 8
    # min_success_fraction: 1.0  # optional override; otherwise inherits qm.min_success_fraction
    slurm_template: submitOrcaBarbun.sh

  train:
    skip: false
    config_template: ""   # empty means use train.final_config_template, then train.config_template
```

Select the subset that receives high-level QM:

```yaml
delta_learning:
  data_selection:
    method: random  # all | random | stride | label_list
    # Fraction of low-level data if 0 < n_structures < 1; otherwise explicit count.
    n_structures: 0.3
    stride: 10
    seed: 123
    label_list_path: ""
```

For example, `n_structures: 0.3` selects 30% of the low-level dataset for
high-level QM, while `n_structures: 500` selects 500 structures.

QM force screening is configured in the validation block:

```yaml
qm:
  validation:
    warning_action: quarantine  # accept | quarantine | reject
    warnings:
      max_abs_force_ev_per_angstrom: 100.0  # 0 disables
```

The validator checks the largest absolute Cartesian force component in every
low-level and generated high-level QM result. The configured `warning_action`
controls whether a threshold crossing is accepted, quarantined, or rejected.
Validation results and reasons are recorded in the QM validation CSV.

Delta YAML runner sequence:

- if `delta_learning.high_level_extxyz` is set, use that file
- otherwise run high-level QM on `delta/delta_selected_low_level.extxyz`
- build `delta/delta_labeled.extxyz`
- train/deploy one delta model unless `delta_learning.train.skip: true`

If high-level QM fails after writing part of the output, rerun the same OpenMLP
command. Existing high-level `extxyz` frames are preserved; OpenMLP rebuilds the
QM progress CSV from accepted and quarantine outputs and retries only unfinished
or failed labels. Quarantined frames remain excluded from delta training and are
not automatically retried.
By default, all selected structures must finish high-level QM
(`min_success_fraction: 1.0`). If you set a lower value such as `0.90`, OpenMLP
continues when that fraction is reached and writes a filtered selected low-level
file containing only labels that succeeded at high level.
For general bootstrap/cycle QM, set `qm.min_success_fraction`; high-level delta
QM inherits that value unless `delta_learning.high_level_qm.min_success_fraction`
is set.

When `delta_learning.high_level_extxyz` is provided, it may contain exactly the
selected labels or a superset; OpenMLP pairs only the selected low-level labels.

Optional ORCA DFT simple-input override:

- `QM_SIMPLE_INPUT` in `test/run_step5_cycles.sh`, or
- `--qm-simple-input` in `test/run_step5_cycles.py`

If unset, OpenMLP uses its default:
`ENGRAD PBE D4 DEF2-TZVP DEF2/J RIJDX MINIPRINT NOPRINTMOS NoKeepInts NOKEEPDENS CHELPG AIM`.
When overriding, include the calculation keyword such as `ENGRAD`.

Optional QM resource controls:

- `QM_N_CORE` in `test/run_step5_cycles.sh`, or `--qm-n-core`
  sets the total CPU budget used by the QM runner.
- `QM_NPROCS` in `test/run_step5_cycles.sh`, or `--qm-nprocs`
  sets `%pal nprocs`. Default: same value as `QM_N_CORE` / `--qm-n-core`.
- `QM_MAXCORE` in `test/run_step5_cycles.sh`, or `--qm-maxcore`
  sets `%maxcore` in MB per core. Default: `2200`.
- `QM_MIN_SUCCESS_FRACTION` in `test/run_step5_cycles.sh`, or
  `--qm-min-success-fraction`, sets the minimum fraction of input frames that
  must be present in bootstrap/cycle QM output before the workflow continues.
  Default: `1.0`.
- `QM_CALCULATE_CHARGES=0` in `test/run_step5_cycles.sh`, or `--skip-qm-charges`
  skips extra charge parsing/calculation arrays such as Hirshfeld, CHELPG, and DDEC.

Slurm template notes:

- Provide two templates: one for QM, one shared compute template for training + AL.
- Optional placeholders supported in templates:
- `{{OPENMLP_COMMAND}}`
- `{{OPENMLP_JOB_NAME}}`
- `{{OPENMLP_WORKDIR}}`
- If `{{OPENMLP_COMMAND}}` is not present, OpenMLP appends the command to the end of the template.
- `--qm-submit-jobs` controls how many QM submissions are launched on the same input extxyz.
- QM uses the same Python as NequIP when `--nequip-bin-dir` is set (uses `<nequip-bin-dir>/python`).
- for duplicate bootstrap/AL QM submissions, pending duplicate QM jobs are cancelled
  only after the output reaches `--qm-min-success-fraction` (running jobs are not cancelled).
- for preflight QM submissions, all configured Slurm jobs are allowed to finish.
- for normal QM submissions, per-structure folders inside `run_<calc_type>_*`
  are removed after QM finishes or duplicate Slurm jobs are cancelled, unless
  `--keep-out-dir` / preflight mode is used.
- preflight keeps per-structure ORCA folders and always writes
  `workdir/preflight_qm/preflight_qm_report.csv` with per-structure status,
  ORCA duration in minutes, GBW filename, and ORCA error file path when available.
- the preflight report is updated during Slurm polling, so successful structures
  appear in the CSV before the whole preflight job set has finished.
- if any preflight structure fails QM or lacks its expected `initial_*.gbw`, step 5 stops
  before bootstrap non-equilibrium generation.
- use `--skip-qm-preflight` only when you intentionally want to bypass this startup check.
- before each QM stage, `initial_*.gbw` files are moved from preflight/bootstrap/previous cycle QM folders
  into the current `run_*` QM folder to warm-start SCF when available; old duplicate GBWs are removed.
- if a multi-structure input lacks molecule header labels, GBW warm-start copying is skipped
  with a warning because `initial_*.gbw` names cannot be matched safely.

If you already have an initial QM-labeled dataset, skip bootstrap:

```bash
python test/run_step5_cycles.py \
  --initial-dataset-extxyz /path/to/initial_qm_dataset.extxyz \
  --cycles 5 \
  --qm-executable-path /path/to/orca
```

Outputs:

- per-cycle folders under `workdir/cycle_XX`
- enriched dataset after each cycle (`enriched_dataset_cycle_XX.extxyz`)
- AL per-molecule selection summary CSV per cycle:
  - `cycle_XX/al/al_per_molecule_selection_summary.csv`
- summary report (`workdir/cycle_report.json`)

Resume behavior:

- step-5 auto-resumes if `workdir/cycle_report.json` already exists
- it continues from the next unfinished cycle using the last `final_dataset`
- within each cycle it also resumes by stage via `cycle_XX/cycle_state.json`:
  if interrupted after AL, restart continues from QM (no retraining)
- to continue, rerun the same command with the same `--workdir`
- preflight, bootstrap, AL QM, and high-level QM share resume bookkeeping:
  accepted and quarantined labels are preserved, stale claims are cleared, and
  failed or unfinished labels are retried. Progress CSVs are backed up first.
- bootstrap reuses `bootstrap/non_eq_geometries.extxyz`; partial QM output does
  not bypass `qm.min_success_fraction`. Restore the original input if it is missing.
- preflight additionally requires each completed label's nonempty starting GBW.
  If missing, the old output is backed up and that frame is recalculated.
  Preflight validation remains disabled and all starting structures must succeed.
- quarantine results are preserved separately and do not count toward the accepted
  fraction. They are not retried automatically merely because they are quarantined.
- concurrent controllers are locked out. If Slurm reports active jobs in the QM
  work directory, restart stops before changing bookkeeping; wait for those jobs
  to finish and rerun. A failed scheduler query also stops restart safely.
- use the same input geometries and labels when resuming. Changed geometries,
  duplicate labels, and overlapping accepted/quarantine labels require resolution
  rather than silently reusing ambiguous results.
