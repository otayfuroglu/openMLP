#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml
from ase import Atoms
from ase.io import read, write

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openmlp import cycles as run_step5_cycles
from openmlp.delta_learning import (
    LOW_ENERGY_KEY,
    LOW_FORCES_KEY,
    build_delta_dataset,
    prepare_low_level_delta_dataset,
    select_delta_structures,
)
from openmlp.qm import qm_calculation_node
from openmlp.qm_resume import inspect_qm_resume
from openmlp.qm_calc.qm_validation import deep_merge
from openmlp.train_nequip import train_nequip_node


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def _as_path(value: str, base_dir: Path) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    path = Path(_expand(text))
    if not path.is_absolute():
        path = base_dir / path
    return str(path.resolve())


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _resolve_keep_out_dir(qm_config: Dict[str, Any]) -> bool:
    outputs_config = qm_config.get("outputs", {}) or {}
    if "rm_out_dir" in qm_config:
        return not _as_bool(qm_config.get("rm_out_dir"), True)
    if "rm_out_dir" in outputs_config:
        return not _as_bool(outputs_config.get("rm_out_dir"), True)
    if "keep_out_dir" in qm_config:
        return _as_bool(qm_config.get("keep_out_dir"), False)
    if "keep_out_dir" in outputs_config:
        return _as_bool(outputs_config.get("keep_out_dir"), False)
    if "keep_completed" in outputs_config:
        return _as_bool(outputs_config.get("keep_completed"), False)
    return False


def _add_arg(args: List[str], flag: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, str) and not value.strip():
        return
    if isinstance(value, list):
        value = ",".join(str(item) for item in value)
    args.extend([flag, str(value)])


def _copy_config(config_path: Path, run_root: Path) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(config_path), str(run_root / "openmlp_config.used.yaml"))


def _load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError("YAML config must be a mapping.")
    return _expand(data)


def _step5_args(config: Dict[str, Any], config_dir: Path, run_root: Path) -> List[str]:
    run = config.get("run", {}) or {}
    structure = config.get("structure", {}) or {}
    qm = config.get("qm", {}) or {}
    train = config.get("train", {}) or {}
    al = config.get("active_learning", {}) or {}
    slurm = config.get("slurm", {}) or {}

    input_structure = _as_path(structure.get("input", "MgF2.xyz"), config_dir)
    bootstrap = config.get("bootstrap", {}) or {}

    args: List[str] = []
    _add_arg(args, "--initial-dataset-extxyz", _as_path(run.get("initial_dataset_extxyz", ""), config_dir))
    _add_arg(args, "--bootstrap-input-structure", input_structure)
    _add_arg(args, "--bootstrap-n-structures", bootstrap.get("n_structures", 200))
    _add_arg(args, "--bootstrap-scale-min", bootstrap.get("scale_min", 0.97))
    _add_arg(args, "--bootstrap-scale-max", bootstrap.get("scale_max", 1.09))
    _add_arg(args, "--bootstrap-max-atom-displacement", bootstrap.get("max_atom_displacement", 0.16))
    _add_arg(args, "--bootstrap-displacement-attempts", bootstrap.get("displacement_attempts", 10000))
    _add_arg(args, "--al-input-structure", _as_path(al.get("input_structure", structure.get("input", "MgF2.xyz")), config_dir))
    _add_arg(args, "--cycles", run.get("cycles", 5))
    _add_arg(args, "--run-root", run_root)

    _add_arg(args, "--qm-executable-path", qm.get("executable_path", ""))
    _add_arg(args, "--qm-simple-input", qm.get("simple_input", ""))
    _add_arg(args, "--qm-calc-type", qm.get("calc_type", "engrad"))
    _add_arg(args, "--qm-calculator-type", qm.get("calculator_type", "orca"))
    _add_arg(args, "--qm-n-core", qm.get("n_core", 24))
    _add_arg(args, "--qm-nprocs", qm.get("nprocs", qm.get("n_core", 24)))
    _add_arg(args, "--qm-maxcore", qm.get("maxcore", 2200))
    _add_arg(args, "--qm-workers-per-job", qm.get("workers_per_job", 0))
    _add_arg(args, "--qm-validation-json", json.dumps(qm.get("validation", {}) or {}))
    _add_arg(args, "--qm-scratch-json", json.dumps(qm.get("scratch", {}) or {}))
    outputs_config = copy.deepcopy(qm.get("outputs", {}) or {})
    keep_qm_out = _resolve_keep_out_dir(qm)
    if "keep_completed" not in outputs_config:
        outputs_config["keep_completed"] = keep_qm_out
    _add_arg(args, "--qm-outputs-json", json.dumps(outputs_config))
    if keep_qm_out:
        args.append("--qm-keep-out-dir")
    if not _as_bool(qm.get("calculate_charges", True), True):
        args.append("--skip-qm-charges")
    if _as_bool(qm.get("use_cohesive_energy", False), False):
        args.append("--qm-use-cohesive-energy")
    _add_arg(args, "--qm-symbols-selfenergy-pair", qm.get("symbols_selfenergy_pair", ""))
    _add_arg(args, "--qm-submit-jobs", qm.get("submit_jobs", 1))
    _add_arg(args, "--qm-min-success-fraction", qm.get("min_success_fraction", 1.0))
    _add_arg(args, "--qm-grace-minutes", (qm.get("completion", {}) or {}).get("grace_minutes"))
    _add_arg(args, "--qm-slurm-template", _as_path(qm.get("slurm_template", ""), config_dir))
    if _as_bool(run.get("skip_preflight", qm.get("skip_preflight", False)), False):
        args.append("--skip-qm-preflight")

    _add_arg(args, "--train-config-template", _as_path(train.get("config_template", PROJECT_ROOT / "openmlp" / "train" / "full.yaml"), config_dir))
    _add_arg(args, "--final-train-config-template", _as_path(train.get("final_config_template", ""), config_dir))
    if _as_bool(train.get("skip_final_train", False), False):
        args.append("--skip-final-train")
    _add_arg(args, "--train-val-ratio", train.get("val_ratio", 0.1))
    _add_arg(args, "--train-num-models", train.get("num_models", 2))
    _add_arg(args, "--train-model-seeds", train.get("model_seeds", ""))
    _add_arg(args, "--train-cuda-devices", train.get("cuda_devices", ""))
    _add_arg(args, "--nequip-command", train.get("nequip_command", "nequip-train"))
    _add_arg(args, "--nequip-deploy-command", train.get("nequip_deploy_command", "nequip-deploy"))
    _add_arg(args, "--nequip-bin-dir", _as_path(train.get("nequip_bin_dir", ""), config_dir))
    _add_arg(args, "--train-slurm-template", _as_path(train.get("slurm_template", ""), config_dir))
    _add_arg(args, "--slurm-poll-seconds", slurm.get("poll_seconds", train.get("slurm_poll_seconds", 15)))

    _add_arg(args, "--al-md-steps", al.get("md_steps", 5000))
    _add_arg(args, "--al-timestep-fs", al.get("timestep_fs", 1.0))
    _add_arg(args, "--al-temperature-k", al.get("temperature_k", 300.0))
    _add_arg(args, "--al-cycle-temp-start-k", al.get("cycle_temp_start_k", al.get("temp_start_k", 300.0)))
    _add_arg(args, "--al-cycle-temp-step-k", al.get("cycle_temp_step_k", al.get("temp_step_k", 0.0)))
    _add_arg(args, "--al-cycle-temp-max-k", al.get("cycle_temp_max_k", al.get("temp_max_k", 300.0)))
    _add_arg(args, "--al-friction", al.get("friction", 0.02))
    _add_arg(args, "--al-energy-eval-interval", al.get("energy_eval_interval", 20))
    _add_arg(args, "--al-structure-check-interval", al.get("structure_check_interval", 20))
    _add_arg(args, "--al-min-interatomic-distance", al.get("min_interatomic_distance", 0.6))
    _add_arg(args, "--al-max-distance-scale", al.get("max_distance_scale", 2.5))
    _add_arg(args, "--al-initial-bond-cutoff-scale", al.get("initial_bond_cutoff_scale", 1.25))
    _add_arg(args, "--al-bond-break-scale", al.get("bond_break_scale", 2.0))
    _add_arg(args, "--al-h-bond-break-scale", al.get("h_bond_break_scale", 1.6))
    _add_arg(args, "--al-recovery-stride-steps", al.get("recovery_stride_steps", 10))
    _add_arg(args, "--al-threshold-warmup-steps", al.get("threshold_warmup_steps", 500))
    _add_arg(args, "--al-target-conformers", al.get("target_conformers", 50))
    _add_arg(args, "--al-max-attempts", al.get("max_attempts", 200))
    _add_arg(args, "--al-rng-seed", al.get("rng_seed", 123))
    _add_arg(args, "--al-device", al.get("device", "cuda"))
    return args


def _run_step5(args: List[str]) -> None:
    old_argv = sys.argv[:]
    try:
        sys.argv = ["run_step5_cycles.py", *[str(arg) for arg in args]]
        run_step5_cycles.main()
    finally:
        sys.argv = old_argv


def _final_dataset_from_report(run_root: Path) -> Path:
    report_path = run_root / "cycle_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Could not find cycle report: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    final_dataset = str(report.get("final_dataset", "") or "").strip()
    if not final_dataset:
        raise ValueError(f"cycle_report.json has no final_dataset: {report_path}")
    path = Path(final_dataset).resolve()
    if not path.exists():
        raise FileNotFoundError(f"final_dataset does not exist: {path}")
    return path


def _run_delta(config: Dict[str, Any], config_dir: Path, run_root: Path) -> Dict[str, Any]:
    delta = config.get("delta_learning", {}) or {}
    data_selection = delta.get("data_selection", {}) or {}
    high_level_qm = delta.get("high_level_qm", {}) or {}
    delta_train = delta.get("train", {}) or {}
    delta_dir = run_root / "delta"
    delta_dir.mkdir(parents=True, exist_ok=True)

    low_level_extxyz_raw = str(delta.get("low_level_extxyz", "") or "").strip()
    if low_level_extxyz_raw:
        low_level_extxyz = Path(_as_path(low_level_extxyz_raw, config_dir))
    else:
        low_level_extxyz = _final_dataset_from_report(run_root)

    ready_low_level = delta_dir / "delta_ready_low_level.extxyz"
    report: Dict[str, Any] = {
        "low_level_source_extxyz": str(low_level_extxyz),
        "prepare_low_level": prepare_low_level_delta_dataset(
            input_extxyz=low_level_extxyz,
            output_extxyz=ready_low_level,
            overwrite=_as_bool(delta.get("overwrite_low_labels", False), False),
        ),
    }
    selected_low_level = _select_delta_subset(
        ready_low_level=ready_low_level,
        data_selection=data_selection,
        config_dir=config_dir,
        delta_dir=delta_dir,
    )
    report["selection"] = selected_low_level["report"]
    selected_low_level_path = selected_low_level["path"]
    if _as_bool(delta.get("stop_after_selection", False), False):
        report["status"] = "stopped_after_selection"
        report_path = delta_dir / "delta_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"delta_learning": report}, indent=2))
        return report

    high_level_extxyz_raw = str(delta.get("high_level_extxyz", "") or "").strip()
    if high_level_extxyz_raw:
        high_level_extxyz = Path(_as_path(high_level_extxyz_raw, config_dir))
        if _extxyz_has_low_level_data(high_level_extxyz):
            selected_low_level_path = high_level_extxyz
    else:
        high_level_result = _run_high_level_qm(
            input_extxyz=selected_low_level_path,
            config=config,
            config_dir=config_dir,
            run_root=run_root,
        )
        high_level_extxyz = Path(high_level_result["high_level_extxyz"])
        selected_low_level_path = Path(high_level_result["matched_low_level_extxyz"])
        report["high_level_qm"] = high_level_result

    delta_labeled_extxyz = delta_dir / "delta_labeled.extxyz"
    delta_force_threshold = _delta_force_threshold(config)
    report["build_delta"] = build_delta_dataset(
        low_level_extxyz=selected_low_level_path,
        high_level_extxyz=high_level_extxyz,
        output_extxyz=delta_labeled_extxyz,
        strict_label_match=_as_bool(delta.get("strict_label_match", True), True),
        max_delta_force_abs=delta_force_threshold,
        filter_report_csv=delta_dir / "delta_force_filter_report.csv",
    )

    if _as_bool(delta_train.get("skip", False), False):
        report["delta_train"] = {"status": "skipped"}
    else:
        report["delta_train"] = _run_delta_train(
            delta_dataset_extxyz=delta_labeled_extxyz,
            config=config,
            config_dir=config_dir,
            run_root=run_root,
        )

    report_path = delta_dir / "delta_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"delta_learning": report}, indent=2))
    return report


def _select_delta_subset(
    ready_low_level: Path,
    data_selection: Dict[str, Any],
    config_dir: Path,
    delta_dir: Path,
) -> Dict[str, Any]:
    method = str(data_selection.get("method", "all") or "all").strip().lower()
    selected_path = delta_dir / "delta_selected_low_level.extxyz"
    label_list_raw = str(data_selection.get("label_list_path", "") or "").strip()
    label_list_path = Path(_as_path(label_list_raw, config_dir)) if label_list_raw else None
    n_structures = data_selection.get("n_structures", None)
    report = select_delta_structures(
        input_extxyz=ready_low_level,
        output_extxyz=selected_path,
        method=method,
        n_structures=None if n_structures in (None, "") else n_structures,
        stride=int(data_selection.get("stride", 1)),
        seed=int(data_selection.get("seed", 123)),
        label_list_path=label_list_path,
    )
    return {"path": selected_path.resolve(), "report": report}


def _run_high_level_qm(
    input_extxyz: Path,
    config: Dict[str, Any],
    config_dir: Path,
    run_root: Path,
) -> Dict[str, Any]:
    delta = config.get("delta_learning", {}) or {}
    high_level_qm = delta.get("high_level_qm", {}) or {}
    base_qm = config.get("qm", {}) or {}
    train = config.get("train", {}) or {}
    slurm = config.get("slurm", {}) or {}
    workdir = run_root / "delta" / "high_level_qm"
    calc_type = str(high_level_qm.get("calc_type", base_qm.get("calc_type", "engrad")))
    calculator_type = str(high_level_qm.get("calculator_type", base_qm.get("calculator_type", "orca")))
    executable_path = str(high_level_qm.get("executable_path", base_qm.get("executable_path", "")) or "")
    simple_input = str(high_level_qm.get("simple_input", "") or "")
    if not simple_input.strip():
        raise ValueError(
            "delta_learning.high_level_qm.simple_input is required when "
            "delta_learning.high_level_extxyz is not provided."
        )
    if calculator_type.lower() == "orca" and not executable_path.strip():
        raise ValueError("delta_learning.high_level_qm.executable_path is required for ORCA high-level QM.")

    n_core = int(high_level_qm.get("n_core", base_qm.get("n_core", 24)))
    nprocs = int(high_level_qm.get("nprocs", base_qm.get("nprocs", n_core)))
    maxcore = int(high_level_qm.get("maxcore", base_qm.get("maxcore", 2200)))
    workers_per_job = int(high_level_qm.get("workers_per_job", base_qm.get("workers_per_job", 0)) or 0)
    validation_config = deep_merge(base_qm.get("validation", {}) or {}, high_level_qm.get("validation", {}) or {})
    scratch_config = deep_merge(base_qm.get("scratch", {}) or {}, high_level_qm.get("scratch", {}) or {})
    outputs_config = deep_merge(base_qm.get("outputs", {}) or {}, high_level_qm.get("outputs", {}) or {})
    calculate_charges = _as_bool(
        high_level_qm.get("calculate_charges", base_qm.get("calculate_charges", True)),
        True,
    )
    submit_jobs = int(high_level_qm.get("submit_jobs", base_qm.get("submit_jobs", 1)))
    min_success_fraction = _parse_success_fraction(
        high_level_qm.get("min_success_fraction", base_qm.get("min_success_fraction", 1.0)),
        key="delta_learning.high_level_qm.min_success_fraction",
    )
    slurm_template_raw = str(high_level_qm.get("slurm_template", "") or "").strip()
    qm_python_path = run_step5_cycles._resolve_python_executable(  # noqa: SLF001
        str(train.get("nequip_bin_dir", "") or "")
    )

    expected_output = workdir / f"{calc_type}_{input_extxyz.name}"
    resume_state = _prepare_qm_resume_from_extxyz(
        qm_workdir=workdir,
        qm_input_extxyz=input_extxyz,
        qm_output_extxyz=expected_output,
    )
    if resume_state["complete"]:
        print(
            "Using complete existing high-level QM output: "
            f"{expected_output} ({resume_state['completed_count']}/{resume_state['input_count']})"
        )
        matched_low_level = expected_output if _extxyz_has_low_level_data(expected_output) else input_extxyz
        return _high_level_qm_result(
            high_level_extxyz=expected_output,
            matched_low_level_extxyz=matched_low_level,
            resume_state=resume_state,
            min_success_fraction=min_success_fraction,
            accepted_partial=False,
        )
    if resume_state["completed_count"] > 0:
        print(
            "Resuming high-level QM from existing output: "
            f"{resume_state['completed_count']}/{resume_state['input_count']} structures already present in "
            f"{expected_output}; missing labels will be recalculated."
        )

    print(f"Running high-level QM: input={input_extxyz}, workdir={workdir}")
    if slurm_template_raw:
        slurm_template = Path(_as_path(slurm_template_raw, config_dir))
        if not slurm_template.exists():
            raise FileNotFoundError(f"High-level QM Slurm template not found: {slurm_template}")
        output_extxyz, _ = run_step5_cycles._run_qm_slurm(  # noqa: SLF001
            qm_input_extxyz=input_extxyz,
            qm_workdir=workdir,
            qm_template=slurm_template,
            qm_submit_jobs=submit_jobs,
            qm_calc_type=calc_type,
            qm_calculator_type=calculator_type,
            qm_executable_path=executable_path,
            qm_simple_input=simple_input,
            qm_python_path=qm_python_path,
            qm_n_core=n_core,
            qm_nprocs=nprocs,
            qm_maxcore=maxcore,
            qm_calculate_charges=calculate_charges,
            poll_seconds=int(slurm.get("poll_seconds", train.get("slurm_poll_seconds", 15))),
            qm_initial_gbw_source_dirs=[],
            qm_min_success_fraction=min_success_fraction,
            qm_grace_minutes=(high_level_qm.get("completion", {}) or {}).get(
                "grace_minutes", (base_qm.get("completion", {}) or {}).get("grace_minutes")
            ),
            enforce_min_success_fraction=False,
            keep_qm_out_dir=(_resolve_keep_out_dir(high_level_qm) if ("outputs" in high_level_qm or "rm_out_dir" in high_level_qm or "keep_out_dir" in high_level_qm) else _resolve_keep_out_dir(base_qm)),
            cancel_on_first_success=True,
            qm_workers_per_job=workers_per_job,
            qm_validation_json=json.dumps(validation_config),
            qm_scratch_json=json.dumps(scratch_config),
            qm_outputs_json=json.dumps(outputs_config),
        )
        post_state = _prepare_qm_resume_from_extxyz(
            qm_workdir=workdir,
            qm_input_extxyz=input_extxyz,
            qm_output_extxyz=output_extxyz,
        )
        return _accept_high_level_qm_result(
            input_extxyz=input_extxyz,
            output_extxyz=output_extxyz,
            post_state=post_state,
            min_success_fraction=min_success_fraction,
        )

    qm_result = qm_calculation_node(
        {
            "qm_input_extxyz": str(input_extxyz),
            "qm_workdir": str(workdir),
            "qm_executable_path": executable_path,
            "qm_simple_input": simple_input,
            "qm_calc_type": calc_type,
            "qm_calculator_type": calculator_type,
            "qm_n_core": n_core,
            "qm_nprocs": nprocs,
            "qm_maxcore": maxcore,
            "qm_workers_per_job": workers_per_job,
            "qm_validation_config": validation_config,
            "qm_scratch_config": scratch_config,
            "qm_outputs_config": outputs_config,
            "qm_keep_out_dir": (_resolve_keep_out_dir(high_level_qm) if ("outputs" in high_level_qm or "rm_out_dir" in high_level_qm or "keep_out_dir" in high_level_qm) else _resolve_keep_out_dir(base_qm)),
            "qm_calculate_charges": calculate_charges,
            "qm_min_success_fraction": min_success_fraction,
            "qm_enforce_min_success_fraction": False,
            "qm_python_path": qm_python_path,
            "qm_use_cohesive_energy": False,
        }
    )
    output_extxyz = Path(qm_result["qm_output_extxyz"]).resolve()
    post_state = _prepare_qm_resume_from_extxyz(
        qm_workdir=workdir,
        qm_input_extxyz=input_extxyz,
        qm_output_extxyz=output_extxyz,
    )
    return _accept_high_level_qm_result(
        input_extxyz=input_extxyz,
        output_extxyz=output_extxyz,
        post_state=post_state,
        min_success_fraction=min_success_fraction,
    )


def _parse_success_fraction(value: Any, key: str) -> float:
    try:
        fraction = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number between 0 and 1.") from exc
    if fraction <= 0.0 or fraction > 1.0:
        raise ValueError(f"{key} must be > 0 and <= 1.")
    return fraction


def _delta_force_threshold(config: Dict[str, Any]) -> float:
    delta = config.get("delta_learning", {}) or {}
    threshold = float(delta.get("max_delta_force_abs", 0.0) or 0.0)
    if threshold < 0.0:
        raise ValueError("delta_learning.max_delta_force_abs must be >= 0.")
    return threshold


def _success_fraction(state: Dict[str, Any]) -> float:
    input_count = int(state.get("input_count", 0) or 0)
    if input_count < 1:
        return 0.0
    return float(state.get("completed_count", 0) or 0) / float(input_count)


def _extxyz_has_low_level_data(extxyz_path: Path) -> bool:
    if not extxyz_path.exists():
        return False
    atoms_list = _read_atoms_list(extxyz_path)
    if not atoms_list:
        return False
    return all(
        LOW_ENERGY_KEY in atoms.info and LOW_FORCES_KEY in atoms.arrays
        for atoms in atoms_list
    )


def _filter_extxyz_by_labels(input_extxyz: Path, output_extxyz: Path, labels: List[str]) -> int:
    label_set = set(labels)
    filtered = [
        atoms
        for atoms in _read_atoms_list(input_extxyz)
        if str(atoms.info.get("label", "") or "").strip() in label_set
    ]
    if len(filtered) != len(label_set):
        raise ValueError(
            "Could not build partial delta low-level file because some completed labels "
            f"were not found in {input_extxyz}."
        )
    output_extxyz.parent.mkdir(parents=True, exist_ok=True)
    if output_extxyz.exists():
        output_extxyz.unlink()
    write(str(output_extxyz), filtered, format="extxyz")
    return len(filtered)


def _high_level_qm_result(
    high_level_extxyz: Path,
    matched_low_level_extxyz: Path,
    resume_state: Dict[str, Any],
    min_success_fraction: float,
    accepted_partial: bool,
) -> Dict[str, Any]:
    return {
        "high_level_extxyz": str(Path(high_level_extxyz).resolve()),
        "matched_low_level_extxyz": str(Path(matched_low_level_extxyz).resolve()),
        "completed_count": int(resume_state.get("completed_count", 0) or 0),
        "input_count": int(resume_state.get("input_count", 0) or 0),
        "missing_count": int(resume_state.get("missing_count", 0) or 0),
        "quarantined_count": int(resume_state.get("quarantined_count", 0) or 0),
        "success_fraction": _success_fraction(resume_state),
        "min_success_fraction": min_success_fraction,
        "accepted_partial": accepted_partial,
    }


def _accept_high_level_qm_result(
    input_extxyz: Path,
    output_extxyz: Path,
    post_state: Dict[str, Any],
    min_success_fraction: float,
) -> Dict[str, Any]:
    if post_state["complete"]:
        matched_low_level = output_extxyz if _extxyz_has_low_level_data(output_extxyz) else input_extxyz
        return _high_level_qm_result(
            high_level_extxyz=output_extxyz,
            matched_low_level_extxyz=matched_low_level,
            resume_state=post_state,
            min_success_fraction=min_success_fraction,
            accepted_partial=False,
        )

    fraction = _success_fraction(post_state)
    if fraction < min_success_fraction:
        raise RuntimeError(
            "High-level QM finished but the selected set is still incomplete: "
            f"{post_state['completed_count']}/{post_state['input_count']} structures are available "
            f"({fraction:.3f}); required min_success_fraction={min_success_fraction:.3f}. "
            "Existing extxyz data was preserved; rerun OpenMLP "
            "to retry unfinished/failed labels (quarantined labels are preserved), or lower qm.min_success_fraction "
            "or delta_learning.high_level_qm.min_success_fraction if this partial set is acceptable."
        )

    completed_labels = list(post_state.get("completed_labels", []))
    if not completed_labels:
        raise RuntimeError("High-level QM partial acceptance failed because no completed labels were recorded.")
    if _extxyz_has_low_level_data(output_extxyz):
        print(
            "WARNING: Accepting partial high-level QM result because success fraction "
            f"{fraction:.3f} >= min_success_fraction={min_success_fraction:.3f}. "
            "Using the high-level extxyz directly for delta calculation because it already "
            f"contains {LOW_ENERGY_KEY}/{LOW_FORCES_KEY}: {output_extxyz}"
        )
        return _high_level_qm_result(
            high_level_extxyz=output_extxyz,
            matched_low_level_extxyz=output_extxyz,
            resume_state=post_state,
            min_success_fraction=min_success_fraction,
            accepted_partial=True,
        )
    matched_low_level = input_extxyz.with_name(f"{input_extxyz.stem}.high_level_success{input_extxyz.suffix}")
    kept_count = _filter_extxyz_by_labels(
        input_extxyz=input_extxyz,
        output_extxyz=matched_low_level,
        labels=completed_labels,
    )
    print(
        "WARNING: Accepting partial high-level QM result because success fraction "
        f"{fraction:.3f} >= min_success_fraction={min_success_fraction:.3f}. "
        f"Using {kept_count}/{post_state['input_count']} structures for delta training; "
        f"matched low-level file: {matched_low_level}"
    )
    return _high_level_qm_result(
        high_level_extxyz=output_extxyz,
        matched_low_level_extxyz=matched_low_level,
        resume_state=post_state,
        min_success_fraction=min_success_fraction,
        accepted_partial=True,
    )


def _read_atoms_list(extxyz_path: Path) -> List[Atoms]:
    atoms_data = read(str(extxyz_path), index=":")
    if isinstance(atoms_data, Atoms):
        return [atoms_data]
    return list(atoms_data)


def _read_unique_labels(extxyz_path: Path) -> List[str]:
    labels: List[str] = []
    seen = set()
    for idx, atoms in enumerate(_read_atoms_list(extxyz_path)):
        label = str(atoms.info.get("label", "") or "").strip()
        if not label:
            raise ValueError(f"Missing label in {extxyz_path} at frame index {idx}.")
        if label in seen:
            continue
        seen.add(label)
        labels.append(label)
    return labels


def _prepare_qm_resume_from_extxyz(qm_workdir, qm_input_extxyz, qm_output_extxyz):
    # Read-only here; synchronization belongs to the guarded QM execution path.
    return inspect_qm_resume(qm_input_extxyz, qm_output_extxyz)


def _first_cuda_device(raw_devices: Any) -> str:
    if isinstance(raw_devices, list):
        return str(raw_devices[0]).strip() if raw_devices else ""
    devices = [part.strip() for part in str(raw_devices or "").split(",") if part.strip()]
    return devices[0] if devices else ""


def _override_or_fallback(overrides: Dict[str, Any], defaults: Dict[str, Any], key: str, fallback: Any = "") -> Any:
    value = overrides.get(key, None)
    if value is None:
        return defaults.get(key, fallback)
    if isinstance(value, str) and not value.strip():
        return defaults.get(key, fallback)
    return value


def _run_delta_train(
    delta_dataset_extxyz: Path,
    config: Dict[str, Any],
    config_dir: Path,
    run_root: Path,
) -> Dict[str, Any]:
    delta = config.get("delta_learning", {}) or {}
    delta_train = delta.get("train", {}) or {}
    train = config.get("train", {}) or {}
    slurm = config.get("slurm", {}) or {}

    train_dir = run_root / "delta" / "train_delta"
    train_dir.mkdir(parents=True, exist_ok=True)
    state_path = train_dir / "delta_train_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    state.setdefault("stage", "start")
    state["dataset_in"] = str(Path(delta_dataset_extxyz).resolve())

    config_template_raw = (
        str(delta_train.get("config_template", "") or "").strip()
        or str(train.get("final_config_template", "") or "").strip()
        or str(train.get("config_template", "") or "").strip()
        or str(PROJECT_ROOT / "openmlp" / "train" / "full.yaml")
    )
    config_template = Path(_as_path(config_template_raw, config_dir))
    state["config_template"] = str(config_template)

    if state.get("stage") == "done":
        deployed_models = [path for path in state.get("deployed_models", []) if Path(path).exists()]
        if deployed_models:
            return {
                "status": "done",
                "resumed": True,
                "dataset_in": state.get("dataset_in"),
                "config_template": state.get("config_template"),
                "deployed_models": deployed_models,
                "train_model_run_dirs": state.get("train_model_run_dirs", []),
                "train_model_log_paths": state.get("train_model_log_paths", []),
            }
        state["stage"] = "start"

    val_ratio = _override_or_fallback(delta_train, train, "val_ratio", 0.1)
    cuda_devices = str(_override_or_fallback(delta_train, train, "cuda_devices", "") or "").strip()
    cuda_devices = cuda_devices or _first_cuda_device(train.get("cuda_devices", ""))
    nequip_bin_dir = str(_override_or_fallback(delta_train, train, "nequip_bin_dir", "") or "")
    nequip_command = str(_override_or_fallback(delta_train, train, "nequip_command", "nequip-train") or "")
    nequip_deploy_command = str(
        _override_or_fallback(delta_train, train, "nequip_deploy_command", "nequip-deploy") or ""
    )
    slurm_template_raw = str(_override_or_fallback(delta_train, train, "slurm_template", "") or "").strip()

    print("\n=== Delta Train Stage ===")
    print(f"Delta training dataset: {delta_dataset_extxyz}")
    print(f"Delta train config template: {config_template}")

    if slurm_template_raw:
        args = argparse.Namespace(
            train_config_template=str(config_template),
            train_val_ratio=val_ratio,
            train_num_models=1,
            train_cuda_devices=cuda_devices,
            nequip_bin_dir=nequip_bin_dir,
            nequip_command=nequip_command,
            nequip_deploy_command=nequip_deploy_command,
            train_slurm_template=_as_path(slurm_template_raw, config_dir),
            slurm_poll_seconds=int(slurm.get("poll_seconds", train.get("slurm_poll_seconds", 15))),
        )
        train_result = run_step5_cycles._train_deploy_slurm(  # noqa: SLF001
            dataset_path=Path(delta_dataset_extxyz).resolve(),
            cycle_dir=train_dir,
            args=args,
            model_seeds=[],
        )
    else:
        train_workdir = train_dir / "train"
        train_result = train_nequip_node(
            {
                "train_dataset_extxyz": str(Path(delta_dataset_extxyz).resolve()),
                "train_config_template": str(config_template),
                "train_config_path": str(train_workdir / "full.delta.auto.yaml"),
                "train_workdir": str(train_workdir),
                "train_val_ratio": val_ratio,
                "train_num_models": 1,
                "train_model_seeds": None,
                "train_cuda_devices": cuda_devices,
                "nequip_bin_dir": nequip_bin_dir,
                "nequip_command": nequip_command,
                "nequip_deploy_command": nequip_deploy_command,
                "train_run": True,
                "deploy_run": True,
            }
        )

    state["deployed_models"] = train_result.get("deployed_model_paths", [])
    state["train_model_run_dirs"] = train_result.get("train_model_run_dirs", [])
    state["train_model_log_paths"] = train_result.get("train_model_log_paths", [])
    state["stage"] = "done"
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    return {
        "status": "done",
        "resumed": False,
        "dataset_in": state["dataset_in"],
        "config_template": state["config_template"],
        "deployed_models": state["deployed_models"],
        "train_model_run_dirs": state["train_model_run_dirs"],
        "train_model_log_paths": state["train_model_log_paths"],
    }


def run_from_config(config_path: Path) -> None:
    config_path = Path(config_path).resolve()
    config_dir = config_path.parent
    config = _load_config(config_path)

    run = config.get("run", {}) or {}
    run_root = Path(_as_path(run.get("root", "cycle_runs"), config_dir))
    resume = _as_bool(run.get("resume", True), True)
    _copy_config(config_path, run_root)

    delta = config.get("delta_learning", {}) or {}
    delta_enabled = _as_bool(delta.get("enabled", False), False)
    has_delta_low_level = bool(str(delta.get("low_level_extxyz", "") or "").strip())
    has_cycle_report = (run_root / "cycle_report.json").exists()
    # A provided delta baseline dataset replaces the main data-generation stage
    # only when delta learning is actually requested.
    run_main_stage = not (delta_enabled and has_delta_low_level)

    if run_main_stage:
        if has_cycle_report:
            print(f"=== OpenMLP main workflow: resume existing run_root={run_root} ===")
        else:
            print(f"=== OpenMLP main workflow: start from scratch run_root={run_root} ===")
        if not resume and (run_root / "cycle_report.json").exists():
            raise RuntimeError(
                "run.resume is false but an existing cycle_report.json was found. "
                "Use a new run.root or remove the old run manually."
            )
        _run_step5(_step5_args(config, config_dir, run_root))
    if delta_enabled:
        print(f"=== OpenMLP delta-learning preparation: run_root={run_root} ===")
        _run_delta(config, config_dir, run_root)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OpenMLP workflow from YAML.")
    parser.add_argument("--config", required=True, help="OpenMLP YAML config file.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_from_config(Path(args.config))


if __name__ == "__main__":
    main()
