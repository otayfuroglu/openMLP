import argparse
import csv
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from ase import Atoms
from ase.io import read, write
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openmlp.active_learning import active_learning_node
from openmlp.non_equilibrium import non_equilibrium_node
from openmlp.qm import (
    apply_cohesive_energy,
    ensure_atomic_self_energies,
    initial_gbw_seed_warning,
    qm_calculation_node,
    seed_initial_gbw_files,
)
from openmlp.qm_calc.atomic_self_energies import default_qm_simple_input, detect_elements
from openmlp.train_nequip import train_nequip_node
from openmlp.qm_resume import prepare_qm_resume, guarded_qm


def _read_atoms(path: Path) -> List[Atoms]:
    data = read(str(path), index=":")
    if isinstance(data, Atoms):
        return [data]
    return list(data)


def _parse_success_fraction(value: float, key: str) -> float:
    try:
        fraction = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number between 0 and 1.") from exc
    if fraction <= 0.0 or fraction > 1.0:
        raise ValueError(f"{key} must be > 0 and <= 1.")
    return fraction


def _unique_labels(atoms_list: List[Atoms]) -> List[str]:
    labels = [str(atoms.info.get("label", "") or "").strip() for atoms in atoms_list]
    if any(not label for label in labels):
        return []
    if len(set(labels)) != len(labels):
        return []
    return labels


def _qm_output_completion(qm_input_extxyz: Path, qm_output_extxyz: Path) -> Dict[str, float | int | str]:
    input_atoms = _read_atoms(qm_input_extxyz)
    output_atoms = _read_atoms(qm_output_extxyz)
    input_count = len(input_atoms)
    output_count = len(output_atoms)
    input_labels = _unique_labels(input_atoms)
    output_labels = _unique_labels(output_atoms)
    if input_labels and output_labels:
        completed_count = len(set(input_labels) & set(output_labels))
        mode = "label"
    else:
        completed_count = min(output_count, input_count)
        mode = "count"
    fraction = float(completed_count) / float(input_count) if input_count else 0.0
    return {
        "input_count": input_count,
        "output_count": output_count,
        "completed_count": completed_count,
        "success_fraction": min(fraction, 1.0),
        "match_mode": mode,
    }


def _merge_extxyz(input_paths: List[Path], output_path: Path) -> int:
    merged_atoms: List[Atoms] = []
    for input_path in input_paths:
        merged_atoms.extend(_read_atoms(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write(str(output_path), merged_atoms, format="extxyz")
    return len(merged_atoms)


def _append_extxyz(src_path: Path, dst_path: Path) -> int:
    if not src_path.exists():
        return 0
    atoms = _read_atoms(src_path)
    if not atoms:
        return 0
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    write(str(dst_path), atoms, format="extxyz", append=dst_path.exists())
    return len(atoms)


def _ensure_al_cycle_labels(al_selected_path: Path, cycle_idx: int) -> int:
    atoms_list = _read_atoms(al_selected_path)
    changed = 0
    seen: set[str] = set()
    for frame_idx, atoms in enumerate(atoms_list):
        label = str(atoms.info.get("label", "") or "").strip()
        has_cycle_attempt = bool(re.search(r"_(?:al|recovery)_c\d{3}_a\d{3}_", label))
        if not label:
            label = f"al_c{cycle_idx:03d}_a001_frame_{frame_idx:06d}"
            changed += 1
        elif not has_cycle_attempt:
            label = f"{label}_c{cycle_idx:03d}_frame_{frame_idx:06d}"
            changed += 1
        if label in seen:
            label = f"{label}_dup{frame_idx:06d}"
            changed += 1
        atoms.info["label"] = label
        seen.add(label)
    if changed:
        write(str(al_selected_path), atoms_list, format="extxyz")
        print(
            f"Updated {changed} AL selected label(s) with cycle information before QM: "
            f"{al_selected_path}"
        )
    return changed


def _merge_int_maps(accumulator: Dict, update: Dict, mode: str = "sum") -> Dict:
    merged = dict(accumulator)
    for key, value in (update or {}).items():
        key_str = str(key)
        if mode == "max":
            merged[key_str] = max(int(merged.get(key_str, 0)), int(value))
        else:
            merged[key_str] = int(merged.get(key_str, 0)) + int(value)
    return merged


def _distribute_counts(total_target: int, n_items: int) -> List[int]:
    if n_items < 1:
        return []
    base = int(total_target) // n_items
    remainder = int(total_target) % n_items
    return [base + (1 if i < remainder else 0) for i in range(n_items)]


def _load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, data: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _al_molecule_labels(input_structure: Optional[Path], fallback_base: str) -> List[str]:
    if input_structure is None or not input_structure.exists():
        return []
    atoms_list = _read_atoms(input_structure)
    return [
        str(atoms.info.get("label", f"{fallback_base}_m{idx:03d}"))
        for idx, atoms in enumerate(atoms_list)
    ]


def _fill_al_summary_from_selected_extxyz(al_result: Dict) -> tuple[Dict[str, int], Dict[str, int]]:
    selected: Dict[str, int] = {}
    recovery: Dict[str, int] = {}
    selected_path_raw = str(al_result.get("al_output_extxyz", "") or "").strip()
    if not selected_path_raw:
        return selected, recovery
    selected_path = Path(selected_path_raw)
    if not selected_path.exists():
        return selected, recovery

    for atoms in _read_atoms(selected_path):
        label = str(atoms.info.get("al_molecule_label", "") or "")
        if not label:
            frame_label = str(atoms.info.get("label", "") or "")
            if "_al_m" in frame_label:
                label = frame_label.split("_al_m", 1)[0]
            elif "_recovery_m" in frame_label:
                label = frame_label.split("_recovery_m", 1)[0]
        if not label:
            label = selected_path.stem
        selected[label] = int(selected.get(label, 0)) + 1
        frame_label = str(atoms.info.get("label", "") or "")
        if "_recovery_m" in frame_label:
            recovery[label] = int(recovery.get(label, 0)) + 1
    return selected, recovery


def _write_al_selection_summary_csv(
    cycle_dir: Path,
    al_result: Dict,
    al_input_structure: Optional[Path] = None,
    target_conformers: Optional[int] = None,
) -> Path:
    al_dir = cycle_dir / "al"
    al_dir.mkdir(parents=True, exist_ok=True)
    csv_path = al_dir / "al_per_molecule_selection_summary.csv"

    targets = al_result.get("al_per_molecule_targets", {}) or {}
    selected = al_result.get("al_per_molecule_selected_counts", {}) or {}
    recovery = al_result.get("al_per_molecule_recovery_counts", {}) or {}
    if not selected:
        inferred_selected, inferred_recovery = _fill_al_summary_from_selected_extxyz(al_result)
        selected = inferred_selected
        if not recovery:
            recovery = inferred_recovery
    if not targets and target_conformers is not None:
        fallback_base = Path(str(al_input_structure)).stem if al_input_structure else "molecule"
        molecule_labels = _al_molecule_labels(al_input_structure, fallback_base)
        if molecule_labels:
            distributed_targets = _distribute_counts(int(target_conformers), len(molecule_labels))
            targets = {
                str(label): int(target)
                for label, target in zip(molecule_labels, distributed_targets)
            }
    labels = sorted(set(targets.keys()) | set(selected.keys()) | set(recovery.keys()))

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["molecule_label", "target", "selected", "recovery_selected"])
        for label in labels:
            writer.writerow(
                [
                    label,
                    int(targets.get(label, 0)),
                    int(selected.get(label, 0)),
                    int(recovery.get(label, 0)),
                ]
            )
    return csv_path


def _structure_label(atoms: Atoms, fallback_base: str, idx: int, total: int) -> str:
    if "label" in atoms.info:
        return str(atoms.info["label"])
    if total == 1:
        return fallback_base
    return f"{fallback_base}_{idx:03d}"


def _prepare_preflight_input(input_path: Path, preflight_dir: Path) -> Tuple[Path, List[str]]:
    atoms_list = _read_atoms(input_path)
    labels_missing = any("label" not in atoms.info for atoms in atoms_list)
    if not labels_missing:
        return input_path, [
            _structure_label(atoms, input_path.stem, idx, len(atoms_list))
            for idx, atoms in enumerate(atoms_list)
        ]

    labeled_atoms: List[Atoms] = []
    labels: List[str] = []
    for idx, atoms in enumerate(atoms_list):
        item = atoms.copy()
        label = _structure_label(item, input_path.stem, idx, len(atoms_list))
        item.info["label"] = label
        item.info["openmlp_preflight_assigned_label"] = True
        labels.append(label)
        labeled_atoms.append(item)

    preflight_input = preflight_dir / input_path.name
    preflight_input.parent.mkdir(parents=True, exist_ok=True)
    write(str(preflight_input), labeled_atoms, format="extxyz")
    print(
        "WARNING: Preflight input had structures without label; "
        f"assigned fallback labels in {preflight_input}."
    )
    return preflight_input, labels


def _parse_orca_duration_minutes(orca_out_path: Path) -> str:
    if not orca_out_path.exists():
        return ""
    text = orca_out_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(
        r"TOTAL\s+RUN\s+TIME:\s*"
        r"(?P<days>\d+)\s*days?\s*"
        r"(?P<hours>\d+)\s*hours?\s*"
        r"(?P<minutes>\d+)\s*minutes?\s*"
        r"(?P<seconds>\d+)\s*seconds?\s*"
        r"(?P<msec>\d+)\s*msec",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return ""
    total_seconds = (
        int(match.group("days")) * 86400
        + int(match.group("hours")) * 3600
        + int(match.group("minutes")) * 60
        + int(match.group("seconds"))
        + int(match.group("msec")) / 1000.0
    )
    return f"{total_seconds / 60.0:.3f}"


def _preflight_label_dir(run_dir: Path, label: str) -> Path:
    return run_dir / label


def _write_preflight_report(
    report_path: Path,
    labels: List[str],
    duration_minutes_by_label: Dict[str, str],
    status_by_label: Dict[str, str],
    gbw_files_by_label: Dict[str, List[Path]],
    error_by_label: Dict[str, str],
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = report_path.with_suffix(report_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "label",
                "status",
                "duration_minutes",
                "gbw_files",
                "error",
            ]
        )
        for label in labels:
            label_gbw_files = gbw_files_by_label.get(label, [])
            label_gbw_names = [path.name for path in label_gbw_files]
            writer.writerow(
                [
                    label,
                    status_by_label.get(label, "failed"),
                    duration_minutes_by_label.get(label, ""),
                    ";".join(label_gbw_names),
                    error_by_label.get(label, ""),
                ]
            )
    tmp_path.replace(report_path)


def _read_successful_qm_labels(qm_output_extxyz: Path) -> Tuple[set[str], str]:
    if not qm_output_extxyz.exists():
        return set(), ""
    try:
        return {
            str(atoms.info["label"])
            for atoms in _read_atoms(qm_output_extxyz)
            if "label" in atoms.info
        }, ""
    except Exception as exc:
        return set(), f"could not read QM output: {exc}"


def _update_preflight_report(
    report_path: Path,
    labels: List[str],
    qm_output_extxyz: Path,
    run_dir: Path,
    final: bool,
    start_time: Optional[float] = None,
    completion_times: Optional[Dict[str, float]] = None,
) -> Dict[str, str]:
    successful_labels, _ = _read_successful_qm_labels(qm_output_extxyz)
    duration_minutes_by_label: Dict[str, str] = {}
    gbw_files_by_label: Dict[str, List[Path]] = {}
    status_by_label: Dict[str, str] = {}
    error_by_label: Dict[str, str] = {}

    for label in labels:
        label_dir = _preflight_label_dir(run_dir, label)
        duration_minutes_by_label[label] = _parse_orca_duration_minutes(label_dir / "orca.out")
        expected_gbw = run_dir / f"initial_{label.split('_')[0]}.gbw"
        gbw_files_by_label[label] = [expected_gbw] if expected_gbw.exists() else []

        if label in successful_labels and gbw_files_by_label[label]:
            status_by_label[label] = "success"
            if completion_times is not None and label not in completion_times:
                completion_times[label] = time.time()
        elif label in successful_labels:
            status_by_label[label] = "missing_gbw" if final else "running"
            if completion_times is not None and label not in completion_times:
                completion_times[label] = time.time()
            if final:
                error_path = label_dir / "orca.err"
                error_by_label[label] = str(error_path.resolve()) if error_path.exists() else ""
        elif final:
            status_by_label[label] = "failed_qm"
            error_path = label_dir / "orca.err"
            error_by_label[label] = str(error_path.resolve()) if error_path.exists() else ""
        elif label_dir.exists():
            status_by_label[label] = "running"
        else:
            status_by_label[label] = "pending"

        if (
            not duration_minutes_by_label[label]
            and start_time is not None
            and completion_times is not None
            and label in completion_times
        ):
            duration_minutes_by_label[label] = f"{(completion_times[label] - start_time) / 60.0:.3f}"

    _write_preflight_report(
        report_path=report_path,
        labels=labels,
        duration_minutes_by_label=duration_minutes_by_label,
        status_by_label=status_by_label,
        gbw_files_by_label=gbw_files_by_label,
        error_by_label=error_by_label,
    )
    return status_by_label


def _run_qm_preflight_slurm(
    bootstrap_input: Path,
    workdir: Path,
    args,
    qm_python_path: str,
) -> Tuple[Path, Path]:
    if not args.qm_slurm_template.strip():
        raise ValueError("QM preflight requires --qm-slurm-template.")
    qm_template = Path(args.qm_slurm_template).resolve()
    if not qm_template.exists():
        raise FileNotFoundError(f"QM Slurm template not found: {qm_template}")

    preflight_dir = workdir / "preflight_qm"
    input_for_qm, expected_labels = _prepare_preflight_input(bootstrap_input, preflight_dir)
    report_path = preflight_dir / "preflight_qm_report.csv"
    qm_workdir = preflight_dir / "qm"
    run_dir = qm_workdir / f"run_{args.qm_calc_type}_{input_for_qm.stem}"
    qm_output_extxyz = qm_workdir / f"{args.qm_calc_type}_{input_for_qm.name}"
    preflight_start_time = time.time()
    preflight_completion_times: Dict[str, float] = {}

    def update_report(final: bool = False) -> Dict[str, str]:
        return _update_preflight_report(
            report_path=report_path,
            labels=expected_labels,
            qm_output_extxyz=qm_output_extxyz,
            run_dir=run_dir,
            final=final,
            start_time=preflight_start_time,
            completion_times=preflight_completion_times,
        )

    update_report(final=False)

    try:
        qm_output_extxyz, _ = _run_qm_slurm(
            qm_input_extxyz=input_for_qm,
            qm_workdir=qm_workdir,
            qm_template=qm_template,
            qm_submit_jobs=args.qm_submit_jobs,
            qm_calc_type=args.qm_calc_type,
            qm_calculator_type=args.qm_calculator_type,
            qm_executable_path=args.qm_executable_path,
            qm_simple_input=args.qm_simple_input,
            qm_python_path=qm_python_path,
            qm_n_core=args.qm_n_core,
            qm_nprocs=args.qm_nprocs,
            qm_maxcore=args.qm_maxcore,
            qm_calculate_charges=not args.skip_qm_charges,
            poll_seconds=args.slurm_poll_seconds,
            qm_initial_gbw_source_dirs=[],
            keep_qm_out_dir=True,
            cancel_on_first_success=False,
            require_gbw=True,
            progress_callback=lambda: update_report(final=False),
            qm_workers_per_job=args.qm_workers_per_job,
            # Preflight prepares starting wavefunctions, not training labels.
            qm_validation_json=json.dumps({"enabled": False}),
            qm_scratch_json=args.qm_scratch_json,
            qm_outputs_json=args.qm_outputs_json,
        )
    except Exception as exc:
        update_report(final=True)
        raise RuntimeError(
            "QM preflight failed before bootstrap. "
            f"Report: {report_path}"
        ) from exc

    status_by_label = update_report(final=True)

    failures = {label: status for label, status in status_by_label.items() if status != "success"}
    if failures:
        details = ", ".join(f"{label}:{status}" for label, status in failures.items())
        raise RuntimeError(
            "QM preflight failed before bootstrap. "
            f"Failures: {details}. Report: {report_path}"
        )

    print(f"QM preflight passed for {len(expected_labels)} structures. Report: {report_path}")
    return report_path, qm_workdir


def _resolve_python_executable(nequip_bin_dir: str) -> str:
    if nequip_bin_dir.strip():
        candidate = (Path(nequip_bin_dir).resolve() / "python")
        if candidate.exists():
            return str(candidate)
    return sys.executable


def _build_slurm_script(
    template_path: Path,
    out_path: Path,
    command: str,
    job_name: str,
    workdir: Path,
) -> Path:
    template_text = template_path.read_text(encoding="utf-8")
    rendered = (
        template_text.replace("{{OPENMLP_COMMAND}}", command)
        .replace("{{OPENMLP_JOB_NAME}}", job_name)
        .replace("{{OPENMLP_WORKDIR}}", str(workdir))
    )
    if "{{OPENMLP_COMMAND}}" not in template_text:
        rendered = rendered.rstrip() + "\n\n" + command + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    return out_path


def _submit_sbatch(script_path: Path, cwd: Path) -> str:
    completed = subprocess.run(
        ["sbatch", str(script_path)],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "sbatch submission failed.\n"
            f"Script: {script_path}\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    stdout = (completed.stdout or "").strip()
    for token in reversed(stdout.split()):
        if token.isdigit():
            return token
    raise RuntimeError(f"Could not parse Slurm job id from sbatch output: {stdout}")


def _wait_for_jobs(job_ids: List[str], poll_seconds: int) -> None:
    pending = set(job_ids)
    while pending:
        for job_id in list(pending):
            completed = subprocess.run(
                ["squeue", "-h", "-j", job_id],
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"squeue failed while waiting for job {job_id}.\n"
                    f"stdout:\n{completed.stdout}\n"
                    f"stderr:\n{completed.stderr}"
                )
            if not (completed.stdout or "").strip():
                pending.remove(job_id)
        if pending:
            time.sleep(max(2, int(poll_seconds)))


def _cancel_jobs(job_ids: List[str], include_running: bool = False) -> None:
    for job_id in job_ids:
        state_result = subprocess.run(
            ["squeue", "-h", "-j", job_id, "-o", "%T"],
            capture_output=True,
            text=True,
            check=False,
        )
        if state_result.returncode != 0:
            stderr = (state_result.stderr or "").lower()
            if "invalid job id" in stderr or "not found" in stderr:
                continue
            raise RuntimeError(
                f"squeue failed while checking whether job {job_id} can be cancelled.\n"
                f"stdout:\n{state_result.stdout}\n"
                f"stderr:\n{state_result.stderr}"
            )
        states = [line.strip().upper() for line in (state_result.stdout or "").splitlines() if line.strip()]
        if not states:
            continue
        if not include_running and not all(state == "PENDING" for state in states):
            print(f"Keeping non-pending Slurm job(s) {job_id}: states={','.join(states)}")
            continue

        completed = subprocess.run(
            ["scancel", job_id],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            # Ignore cancellation races (already finished/not found).
            stderr = (completed.stderr or "").lower()
            if "invalid job id" in stderr or "already" in stderr or "not found" in stderr:
                continue
        else:
            print(f"Cancelled Slurm job {job_id}.")


def _cleanup_qm_run_subdirs(qm_workdir: Path, qm_calc_type: str, qm_input_name: str) -> int:
    run_dir = qm_workdir / f"run_{qm_calc_type}_{Path(qm_input_name).stem}"
    if not run_dir.exists() or not run_dir.is_dir():
        return 0
    removed = 0
    for child in run_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
            removed += 1
    return removed


@guarded_qm
def _run_qm_slurm(
    qm_input_extxyz: Path,
    qm_workdir: Path,
    qm_template: Path,
    qm_submit_jobs: int,
    qm_calc_type: str,
    qm_calculator_type: str,
    qm_executable_path: str,
    qm_simple_input: str,
    qm_python_path: str,
    qm_n_core: int,
    qm_nprocs: int,
    qm_maxcore: int,
    qm_calculate_charges: bool,
    poll_seconds: int,
    qm_initial_gbw_source_dirs: List[str],
    qm_min_success_fraction: float = 1.0,
    enforce_min_success_fraction: bool = True,
    keep_qm_out_dir: bool = False,
    cancel_on_first_success: bool = True,
    progress_callback: Optional[Callable[[], None]] = None,
    qm_workers_per_job: int = 0,
    qm_validation_json: str = "{}",
    qm_scratch_json: str = "{}",
    qm_outputs_json: str = "{}",
    qm_grace_minutes: Optional[float] = None,
    require_gbw: bool = False,
) -> Tuple[Path, Path]:
    runner_script = PROJECT_ROOT / "openmlp" / "qm_calc" / "runCalculateGeomWithQM.py"
    if qm_grace_minutes is not None:
        qm_grace_minutes = float(qm_grace_minutes)
        if not 0 <= qm_grace_minutes < float("inf"):
            raise ValueError("QM completion.grace_minutes must be finite and >= 0")
    if not runner_script.exists():
        raise FileNotFoundError(f"QM runner script not found: {runner_script}")
    qm_workdir.mkdir(parents=True, exist_ok=True)
    qm_min_success_fraction = _parse_success_fraction(
        qm_min_success_fraction,
        "qm_min_success_fraction",
    )
    qm_input_staged = qm_workdir / qm_input_extxyz.name
    if qm_input_extxyz.resolve() != qm_input_staged.resolve():
        qm_input_staged.write_bytes(qm_input_extxyz.read_bytes())
    gbw_warning = initial_gbw_seed_warning(qm_input_staged)
    moved_gbw = 0
    if gbw_warning:
        print(f"WARNING: {gbw_warning}")
    else:
        moved_gbw = seed_initial_gbw_files(
            qm_input_name=qm_input_staged.name,
            calc_type=qm_calc_type,
            qm_workdir=qm_workdir,
            source_dirs=qm_initial_gbw_source_dirs,
        )

    expected_output = qm_workdir / f"{qm_calc_type}_{qm_input_staged.name}"
    resume = prepare_qm_resume(qm_workdir, qm_input_staged, expected_output,
                               require_gbw=require_gbw)
    if not resume["missing_labels"]:
        if enforce_min_success_fraction and resume["success_fraction"] < qm_min_success_fraction:
            raise RuntimeError("QM accepted fraction is below min_success_fraction; remaining results are quarantined.")
        if not expected_output.exists():
            raise RuntimeError("No accepted QM results; all completed results are quarantined.")
        return expected_output, expected_output.with_suffix(".csv")
    job_ids: List[str] = []
    slurm_scripts_dir = qm_workdir / "slurm_scripts"
    for idx in range(1, int(qm_submit_jobs) + 1):
        marker_path = qm_workdir / f"qm_job_{idx:03d}.ok"
        fail_marker_path = qm_workdir / f"qm_job_{idx:03d}.fail"
        log_path = qm_workdir / f"qm_job_{idx:03d}.log"
        keep_out_arg = "--keep-out-dir " if keep_qm_out_dir else ""
        cmd = (
            f"cd {shlex.quote(str(qm_workdir))}\n"
            f"{shlex.quote(str(qm_python_path))} {shlex.quote(str(runner_script))} "
            f"-in_extxyz {shlex.quote(str(qm_input_staged))} "
            f"-qm_executable_path {shlex.quote(str(qm_executable_path))} "
            f"-calc_type {shlex.quote(str(qm_calc_type))} "
            f"-calculator_type {shlex.quote(str(qm_calculator_type))} "
            f"-n_core {int(qm_n_core)} "
            f"-qm_nprocs {int(qm_nprocs)} "
            f"-qm_maxcore {int(qm_maxcore)} "
            f"-qm_workers_per_job {int(qm_workers_per_job)} "
            f"-qm_validation_json {shlex.quote(str(qm_validation_json or '{}'))} "
            f"-qm_scratch_json {shlex.quote(str(qm_scratch_json or '{}'))} "
            f"-qm_outputs_json {shlex.quote(str(qm_outputs_json or '{}'))} "
            f"-calculate_charges {1 if qm_calculate_charges else 0} "
            f"{('-qm_simple_input ' + shlex.quote(str(qm_simple_input)) + ' ') if str(qm_simple_input).strip() else ''}"
            f"{keep_out_arg}"
            f"> {shlex.quote(str(log_path))} 2>&1\n"
            "rc=$?\n"
            "if [ \"$rc\" -eq 0 ]; then\n"
            f"  touch {shlex.quote(str(marker_path))}\n"
            "else\n"
            f"  touch {shlex.quote(str(fail_marker_path))}\n"
            "fi\n"
            "exit \"$rc\""
        )
        job_script = _build_slurm_script(
            template_path=qm_template,
            out_path=slurm_scripts_dir / f"submit_qm_{idx:03d}.sh",
            command=cmd,
            job_name=f"openmlp_qm_{idx:03d}",
            workdir=qm_workdir,
        )
        job_ids.append(_submit_sbatch(job_script, qm_workdir))

    pending_by_job: Dict[str, int] = {job_id: idx for idx, job_id in enumerate(job_ids, start=1)}
    success_markers = 0
    grace_started = None
    while pending_by_job:
        if progress_callback is not None:
            progress_callback()
        success_markers = 0
        for idx in range(1, int(qm_submit_jobs) + 1):
            marker_path = qm_workdir / f"qm_job_{idx:03d}.ok"
            if marker_path.exists():
                success_markers += 1

        completion = None
        if success_markers > 0 and expected_output.exists():
            try:
                completion = _qm_output_completion(qm_input_staged, expected_output)
            except Exception as exc:
                print(f"WARNING: Could not inspect QM output completion yet: {exc}")

        if (
            cancel_on_first_success
            and completion is not None
            and float(completion["success_fraction"]) >= qm_min_success_fraction
        ):
            if qm_grace_minutes is not None:
                if grace_started is None:
                    grace_started = time.monotonic()
                    print(f"QM target reached; starting {qm_grace_minutes:g}-minute grace period.")
                    _cancel_jobs(list(pending_by_job.keys()))
                if time.monotonic() - grace_started < qm_grace_minutes * 60:
                    for job_id in list(pending_by_job):
                        result = subprocess.run(
                            ["squeue", "-h", "-j", job_id],
                            capture_output=True, text=True, check=True,
                        )
                        if not result.stdout.strip():
                            pending_by_job.pop(job_id)
                    if pending_by_job:
                        time.sleep(max(2, int(poll_seconds)))
                    continue
            cancelled_job_ids = list(pending_by_job.keys())
            _cancel_jobs(cancelled_job_ids, include_running=qm_grace_minutes is not None)
            _wait_for_jobs(cancelled_job_ids, poll_seconds)
            if not keep_qm_out_dir:
                removed_dirs = _cleanup_qm_run_subdirs(
                    qm_workdir=qm_workdir,
                    qm_calc_type=qm_calc_type,
                    qm_input_name=qm_input_staged.name,
                )
                if removed_dirs:
                    print(f"Removed {removed_dirs} leftover QM run directories in {qm_workdir}.")
            break

        for job_id in list(pending_by_job.keys()):
            completed = subprocess.run(
                ["squeue", "-h", "-j", job_id],
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"squeue failed while waiting for QM job {job_id}.\n"
                    f"stdout:\n{completed.stdout}\n"
                    f"stderr:\n{completed.stderr}"
                )
            if not (completed.stdout or "").strip():
                pending_by_job.pop(job_id, None)

        if pending_by_job:
            time.sleep(max(2, int(poll_seconds)))

    if progress_callback is not None:
        progress_callback()

    success_markers = 0
    for idx in range(1, int(qm_submit_jobs) + 1):
        marker_path = qm_workdir / f"qm_job_{idx:03d}.ok"
        if marker_path.exists():
            success_markers += 1
    if success_markers < 1:
        if not keep_qm_out_dir:
            removed_dirs = _cleanup_qm_run_subdirs(
                qm_workdir=qm_workdir,
                qm_calc_type=qm_calc_type,
                qm_input_name=qm_input_staged.name,
            )
            if removed_dirs:
                print(f"Removed {removed_dirs} leftover QM run directories in {qm_workdir}.")
        raise RuntimeError(
            f"All submitted QM jobs failed (0/{qm_submit_jobs} success markers). "
            f"Check logs in {qm_workdir}."
        )
    if not expected_output.exists():
        raise FileNotFoundError(f"Expected QM output not found: {expected_output}")
    completion = _qm_output_completion(qm_input_staged, expected_output)
    output_count = int(completion["output_count"])
    completed_count = int(completion["completed_count"])
    input_count = int(completion["input_count"])
    success_fraction = float(completion["success_fraction"])
    removed_dirs = 0
    if not keep_qm_out_dir:
        removed_dirs = _cleanup_qm_run_subdirs(
            qm_workdir=qm_workdir,
            qm_calc_type=qm_calc_type,
            qm_input_name=qm_input_staged.name,
        )
    if enforce_min_success_fraction and success_fraction < qm_min_success_fraction:
        raise RuntimeError(
            "QM finished but too few structures were successfully written: "
            f"{completed_count}/{input_count} structures are available "
            f"({success_fraction:.3f}); required qm_min_success_fraction="
            f"{qm_min_success_fraction:.3f}. output={expected_output}"
        )
    print(
        f"QM Slurm completed: submissions={qm_submit_jobs}, success_markers={success_markers}, "
        f"input_structures={input_count}, output_structures={output_count}, "
        f"completed_structures={completed_count}, success_fraction={success_fraction:.3f}, "
        f"min_success_fraction={qm_min_success_fraction:.3f}, match_mode={completion['match_mode']}, "
        f"moved_initial_gbw={moved_gbw}, "
        f"removed_qm_run_dirs={removed_dirs}."
    )
    return expected_output, expected_output.with_suffix(".csv")


def _train_deploy_slurm(
    dataset_path: Path,
    cycle_dir: Path,
    args,
    model_seeds: List[int],
) -> Dict:
    train_workdir = cycle_dir / "train"
    prep_state = {
        "train_dataset_extxyz": str(dataset_path),
        "train_config_template": args.train_config_template,
        "train_config_path": str(train_workdir / "full.auto.yaml"),
        "train_workdir": str(train_workdir),
        "train_val_ratio": args.train_val_ratio,
        "train_num_models": args.train_num_models,
        "train_model_seeds": model_seeds if model_seeds else None,
        "train_cuda_devices": args.train_cuda_devices,
        "nequip_bin_dir": args.nequip_bin_dir,
        "nequip_command": args.nequip_command,
        "nequip_deploy_command": args.nequip_deploy_command,
        "train_run": False,
        "deploy_run": False,
    }
    prep_result = train_nequip_node(prep_state)
    command_parts_list = prep_result.get("train_model_command_parts", [])
    exec_dirs = prep_result.get("train_model_exec_dirs", [])
    if not command_parts_list or not exec_dirs:
        raise RuntimeError("Training preparation did not produce model commands/exec dirs.")

    job_ids: List[str] = []
    train_template = Path(args.train_slurm_template).resolve()
    if not train_template.exists():
        raise FileNotFoundError(f"Training Slurm template not found: {train_template}")
    slurm_scripts_dir = train_workdir / "slurm_scripts"
    for idx, (parts, exec_dir) in enumerate(zip(command_parts_list, exec_dirs), start=1):
        marker_path = train_workdir / f"train_job_{idx:03d}.ok"
        fail_marker_path = train_workdir / f"train_job_{idx:03d}.fail"
        log_path = train_workdir / f"train_job_{idx:03d}.log"
        cmd = (
            f"cd {shlex.quote(str(exec_dir))}\n"
            f"{' '.join(shlex.quote(str(part)) for part in parts)} "
            f"> {shlex.quote(str(log_path))} 2>&1\n"
            "rc=$?\n"
            "if [ \"$rc\" -eq 0 ]; then\n"
            f"  touch {shlex.quote(str(marker_path))}\n"
            "else\n"
            f"  touch {shlex.quote(str(fail_marker_path))}\n"
            "fi\n"
            "exit \"$rc\""
        )
        job_script = _build_slurm_script(
            template_path=train_template,
            out_path=slurm_scripts_dir / f"submit_train_{idx:03d}.sh",
            command=cmd,
            job_name=f"openmlp_train_{idx:03d}",
            workdir=Path(exec_dir),
        )
        job_ids.append(_submit_sbatch(job_script, train_workdir))
    _wait_for_jobs(job_ids, poll_seconds=args.slurm_poll_seconds)
    for idx in range(1, len(job_ids) + 1):
        marker_path = train_workdir / f"train_job_{idx:03d}.ok"
        if not marker_path.exists():
            raise RuntimeError(
                f"Training Slurm job {idx} finished without success marker: {marker_path}. "
                f"Check logs in {train_workdir}."
            )

    deploy_state = dict(prep_state)
    deploy_state["train_run"] = False
    deploy_state["deploy_run"] = True
    return train_nequip_node(deploy_state)


def _resolve_command_parts(command: str, bin_dir: str, executable_name: str) -> List[str]:
    parts = shlex.split(command)
    if not parts:
        raise ValueError(f"Command is empty for {executable_name}.")
    if bin_dir.strip() and parts[0] == executable_name:
        parts[0] = str((Path(bin_dir).resolve() / executable_name))
    return parts


def _resolve_cuda_devices_from_args(train_cuda_devices: str, n_models: int) -> List[str]:
    devices = [part.strip() for part in train_cuda_devices.split(",") if part.strip()]
    if not devices:
        return ["" for _ in range(n_models)]
    return [devices[i % len(devices)] for i in range(n_models)]


def _python_module_command(python_path: str, module_name: str) -> str:
    return (
        f"PYTHONPATH={shlex.quote(str(PROJECT_ROOT))}:${{PYTHONPATH:-}} "
        f"{shlex.quote(str(python_path))} -m {shlex.quote(module_name)}"
    )


def _run_train_deploy_al_single_slurm(
    dataset_path: Path,
    cycle_dir: Path,
    al_input_structure: Path,
    args,
    model_seeds: List[int],
    compute_python_path: str,
    cycle_temperature_k: float,
    cycle_idx: int,
) -> Dict:
    train_workdir = cycle_dir / "train"
    template = Path(args.train_slurm_template).resolve()
    if not template.exists():
        raise FileNotFoundError(f"Compute Slurm template not found: {template}")
    prep_state = {
        "train_dataset_extxyz": str(dataset_path),
        "train_config_template": args.train_config_template,
        "train_config_path": str(train_workdir / "full.auto.yaml"),
        "train_workdir": str(train_workdir),
        "train_val_ratio": args.train_val_ratio,
        "train_num_models": args.train_num_models,
        "train_model_seeds": model_seeds if model_seeds else None,
        "train_cuda_devices": args.train_cuda_devices,
        "nequip_bin_dir": args.nequip_bin_dir,
        "nequip_command": args.nequip_command,
        "nequip_deploy_command": args.nequip_deploy_command,
        "train_run": False,
        "deploy_run": False,
    }
    prep_result = train_nequip_node(prep_state)
    train_cmd_parts_list = prep_result.get("train_model_command_parts", [])
    exec_dirs = prep_result.get("train_model_exec_dirs", [])
    config_paths = prep_result.get("train_model_config_paths", [])
    resolved_seeds = prep_result.get("train_model_seeds", [])
    if not train_cmd_parts_list or not exec_dirs or not config_paths:
        raise RuntimeError("Training preparation did not produce model commands/configs.")

    deploy_cmd_base = _resolve_command_parts(
        args.nequip_deploy_command,
        args.nequip_bin_dir,
        "nequip-deploy",
    )
    cuda_devices = _resolve_cuda_devices_from_args(args.train_cuda_devices, len(train_cmd_parts_list))

    al_workdir = cycle_dir / "al"
    al_workdir.mkdir(parents=True, exist_ok=True)
    al_selected_path = al_workdir / "al_selected_non_eq_geoms.extxyz"
    al_result_json = al_workdir / "al_result.json"

    train_launch_blocks: List[str] = []
    train_wait_blocks: List[str] = []
    deploy_blocks: List[str] = []
    deployed_models: List[str] = []
    for i, (cmd_parts, exec_dir, cfg_path, seed) in enumerate(
        zip(train_cmd_parts_list, exec_dirs, config_paths, resolved_seeds),
        start=1,
    ):
        train_log = train_workdir / f"train_job_{i:03d}.log"
        train_ok = train_workdir / f"train_job_{i:03d}.ok"
        train_fail = train_workdir / f"train_job_{i:03d}.fail"
        with open(cfg_path, "r", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle)
        model_root = Path(str(cfg["root"])).resolve()
        run_name = str(cfg["run_name"])
        deploy_out = train_workdir / f"deployed_model_seed{seed}.pth"
        deploy_log = train_workdir / f"deploy_job_{i:03d}.log"
        deploy_ok = train_workdir / f"deploy_job_{i:03d}.ok"
        deploy_fail = train_workdir / f"deploy_job_{i:03d}.fail"
        deployed_models.append(str(deploy_out.resolve()))
        device = cuda_devices[i - 1]
        env_prefix = f"CUDA_VISIBLE_DEVICES={shlex.quote(device)} " if device else ""
        train_launch_blocks.append(
            "(\n"
            f"cd {shlex.quote(str(exec_dir))}\n"
            f"{env_prefix}{' '.join(shlex.quote(str(p)) for p in cmd_parts)} "
            f"> {shlex.quote(str(train_log))} 2>&1\n"
            "rc=$?\n"
            "if [ \"$rc\" -eq 0 ]; then\n"
            f"  touch {shlex.quote(str(train_ok))}\n"
            "else\n"
            f"  touch {shlex.quote(str(train_fail))}\n"
            "fi\n"
            "exit \"$rc\"\n"
            ") &\n"
            f"pid{i}=$!"
        )
        train_wait_blocks.append(
            f"wait \"$pid{i}\"\n"
            "rc=$?\n"
            "if [ \"$rc\" -ne 0 ]; then\n"
            "  exit \"$rc\"\n"
            "fi"
        )
        deploy_blocks.append(
            f"cd {shlex.quote(str(train_workdir))}\n"
            f"TRAIN_DIR=$(find {shlex.quote(str(model_root))} -maxdepth 1 -mindepth 1 -type d "
            f"-name {shlex.quote(run_name + '*')} -print | sort | tail -n 1)\n"
            "if [ -z \"$TRAIN_DIR\" ]; then\n"
            f"  echo \"Could not resolve train dir for run_name={run_name}\" > {shlex.quote(str(deploy_log))}\n"
            f"  touch {shlex.quote(str(deploy_fail))}\n"
            "  exit 1\n"
            "fi\n"
            f"{' '.join(shlex.quote(str(p)) for p in deploy_cmd_base)} "
            f"build --train-dir \"$TRAIN_DIR\" {shlex.quote(str(deploy_out))} "
            f"> {shlex.quote(str(deploy_log))} 2>&1\n"
            "rc=$?\n"
            "if [ \"$rc\" -eq 0 ]; then\n"
            f"  touch {shlex.quote(str(deploy_ok))}\n"
            "else\n"
            f"  touch {shlex.quote(str(deploy_fail))}\n"
            "  exit \"$rc\"\n"
            "fi"
        )

    al_log = al_workdir / "al_job.log"
    al_ok = al_workdir / "al_job.ok"
    al_fail = al_workdir / "al_job.fail"
    al_command = (
        f"cd {shlex.quote(str(al_workdir))}\n"
        f"{_python_module_command(compute_python_path, 'openmlp.active_learning_cli')} "
        f"--input-structure {shlex.quote(str(al_input_structure))} "
        f"--model1-path {shlex.quote(str(deployed_models[0]))} "
        f"--model2-path {shlex.quote(str(deployed_models[1]))} "
        f"--output-extxyz {shlex.quote(str(al_selected_path))} "
        f"--md-steps {int(args.al_md_steps)} "
        f"--timestep-fs {float(args.al_timestep_fs)} "
        f"--temperature-k {float(cycle_temperature_k)} "
        f"--friction {float(args.al_friction)} "
        f"--energy-eval-interval {int(args.al_energy_eval_interval)} "
        f"--structure-check-interval {int(args.al_structure_check_interval)} "
        f"--min-interatomic-distance {float(args.al_min_interatomic_distance)} "
        f"--max-distance-scale {float(args.al_max_distance_scale)} "
        f"--initial-bond-cutoff-scale {float(args.al_initial_bond_cutoff_scale)} "
        f"--bond-break-scale {float(args.al_bond_break_scale)} "
        f"--h-bond-break-scale {float(args.al_h_bond_break_scale)} "
        f"--recovery-stride-steps {int(args.al_recovery_stride_steps)} "
        f"--threshold-warmup-steps {int(args.al_threshold_warmup_steps)} "
        f"--target-conformers {int(args.al_target_conformers)} "
        f"--rng-seed {int(args.al_rng_seed + cycle_idx - 1)} "
        f"--cycle-index {int(cycle_idx)} "
        f"--device {shlex.quote(str(args.al_device))} "
        "--retry-until-target "
        f"--max-attempts {int(args.al_max_attempts)} "
        f"--result-json {shlex.quote(str(al_result_json))} "
        f"> {shlex.quote(str(al_log))} 2>&1\n"
        "rc=$?\n"
        "if [ \"$rc\" -eq 0 ]; then\n"
        f"  touch {shlex.quote(str(al_ok))}\n"
        "else\n"
        f"  touch {shlex.quote(str(al_fail))}\n"
        "  exit \"$rc\"\n"
        "fi"
    )

    full_command = "\n\n".join(train_launch_blocks + train_wait_blocks + deploy_blocks + [al_command])
    slurm_script = _build_slurm_script(
        template_path=template,
        out_path=(cycle_dir / "slurm_scripts" / "submit_train_deploy_al.sh"),
        command=full_command,
        job_name=f"openmlp_train_al_c{cycle_idx:02d}",
        workdir=cycle_dir,
    )
    job_id = _submit_sbatch(slurm_script, cycle_dir)
    _wait_for_jobs([job_id], poll_seconds=args.slurm_poll_seconds)
    if not al_ok.exists():
        raise RuntimeError(
            f"Combined train/deploy/AL Slurm job failed. Check logs in {train_workdir} and {al_workdir}."
        )
    if not al_result_json.exists():
        raise FileNotFoundError(f"AL result JSON not found after Slurm run: {al_result_json}")
    for model_path in deployed_models:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Expected deployed model not found: {model_path}")
    al_result = json.loads(al_result_json.read_text(encoding="utf-8"))
    return {
        "deployed_model_paths": deployed_models,
        "al_result": al_result,
    }


def _run_al_slurm(
    cycle_dir: Path,
    al_input_structure: Path,
    deployed_models: List[str],
    args,
    compute_python_path: str,
    cycle_temperature_k: float,
    cycle_idx: int,
) -> Dict:
    if len(deployed_models) < 2:
        raise RuntimeError("AL requires two deployed models.")
    template = Path(args.train_slurm_template).resolve()
    if not template.exists():
        raise FileNotFoundError(f"Compute Slurm template not found: {template}")
    al_workdir = cycle_dir / "al"
    al_workdir.mkdir(parents=True, exist_ok=True)
    al_selected_path = al_workdir / "al_selected_non_eq_geoms.extxyz"
    al_result_json = al_workdir / "al_result.json"
    marker_path = al_workdir / "al_job.ok"
    fail_marker_path = al_workdir / "al_job.fail"
    log_path = al_workdir / "al_job.log"
    cmd = (
        f"cd {shlex.quote(str(al_workdir))}\n"
        f"{_python_module_command(compute_python_path, 'openmlp.active_learning_cli')} "
        f"--input-structure {shlex.quote(str(al_input_structure))} "
        f"--model1-path {shlex.quote(str(deployed_models[0]))} "
        f"--model2-path {shlex.quote(str(deployed_models[1]))} "
        f"--output-extxyz {shlex.quote(str(al_selected_path))} "
        f"--md-steps {int(args.al_md_steps)} "
        f"--timestep-fs {float(args.al_timestep_fs)} "
        f"--temperature-k {float(cycle_temperature_k)} "
        f"--friction {float(args.al_friction)} "
        f"--energy-eval-interval {int(args.al_energy_eval_interval)} "
        f"--structure-check-interval {int(args.al_structure_check_interval)} "
        f"--min-interatomic-distance {float(args.al_min_interatomic_distance)} "
        f"--max-distance-scale {float(args.al_max_distance_scale)} "
        f"--initial-bond-cutoff-scale {float(args.al_initial_bond_cutoff_scale)} "
        f"--bond-break-scale {float(args.al_bond_break_scale)} "
        f"--h-bond-break-scale {float(args.al_h_bond_break_scale)} "
        f"--recovery-stride-steps {int(args.al_recovery_stride_steps)} "
        f"--threshold-warmup-steps {int(args.al_threshold_warmup_steps)} "
        f"--target-conformers {int(args.al_target_conformers)} "
        f"--rng-seed {int(args.al_rng_seed + cycle_idx - 1)} "
        f"--cycle-index {int(cycle_idx)} "
        f"--device {shlex.quote(str(args.al_device))} "
        "--retry-until-target "
        f"--max-attempts {int(args.al_max_attempts)} "
        f"--result-json {shlex.quote(str(al_result_json))} "
        f"> {shlex.quote(str(log_path))} 2>&1\n"
        "rc=$?\n"
        "if [ \"$rc\" -eq 0 ]; then\n"
        f"  touch {shlex.quote(str(marker_path))}\n"
        "else\n"
        f"  touch {shlex.quote(str(fail_marker_path))}\n"
        "fi\n"
        "exit \"$rc\""
    )
    slurm_script = _build_slurm_script(
        template_path=template,
        out_path=(al_workdir / "slurm_scripts" / "submit_al.sh"),
        command=cmd,
        job_name="openmlp_al",
        workdir=al_workdir,
    )
    job_id = _submit_sbatch(slurm_script, al_workdir)
    _wait_for_jobs([job_id], poll_seconds=args.slurm_poll_seconds)
    if not marker_path.exists():
        raise RuntimeError(f"AL Slurm job failed. See log: {log_path}")
    if not al_result_json.exists():
        raise FileNotFoundError(f"AL result JSON not found: {al_result_json}")
    return json.loads(al_result_json.read_text(encoding="utf-8"))


def _run_al_until_target_local(
    cycle_dir: Path,
    al_input_structure: Path,
    deployed_models: List[str],
    args,
    cycle_temperature_k: float,
    cycle_idx: int,
) -> Dict:
    al_workdir = cycle_dir / "al"
    al_workdir.mkdir(parents=True, exist_ok=True)
    final_output = al_workdir / "al_selected_non_eq_geoms.extxyz"
    if final_output.exists():
        final_output.unlink()

    total_selected = 0
    total_recovery = 0
    attempts = 0
    terminated_early_any = False
    termination_reasons: List[str] = []
    last_result: Dict = {}
    per_molecule_targets: Dict = {}
    per_molecule_selected: Dict = {}
    per_molecule_recovery: Dict = {}
    target = int(args.al_target_conformers)

    while total_selected < target:
        attempts += 1
        if attempts > int(args.al_max_attempts):
            raise RuntimeError(
                f"AL retry reached max attempts ({args.al_max_attempts}) before target={target}. "
                f"selected={total_selected}"
            )
        remaining = target - total_selected
        attempt_output = al_workdir / f"al_selected_non_eq_geoms.attempt_{attempts:03d}.extxyz"
        last_result = active_learning_node(
            {
                "al_input_structure": str(al_input_structure),
                "deployed_model_paths": deployed_models,
                "al_output_extxyz": str(attempt_output),
                "al_md_steps": args.al_md_steps,
                "al_timestep_fs": args.al_timestep_fs,
                "al_temperature_k": cycle_temperature_k,
                "al_friction": args.al_friction,
                "al_energy_eval_interval": args.al_energy_eval_interval,
                "al_structure_check_interval": args.al_structure_check_interval,
                "al_min_interatomic_distance": args.al_min_interatomic_distance,
                "al_max_distance_scale": args.al_max_distance_scale,
                "al_initial_bond_cutoff_scale": args.al_initial_bond_cutoff_scale,
                "al_bond_break_scale": args.al_bond_break_scale,
                "al_h_bond_break_scale": args.al_h_bond_break_scale,
                "al_recovery_stride_steps": args.al_recovery_stride_steps,
                "al_recovery_enabled": True,
                "al_threshold_warmup_steps": args.al_threshold_warmup_steps,
                "al_target_conformers": remaining,
                "al_rng_seed": args.al_rng_seed + cycle_idx - 1 + attempts - 1,
                "al_cycle_index": cycle_idx,
                "al_attempt_index": attempts,
                "al_device": args.al_device,
            }
        )
        selected_now = int(last_result.get("al_selected_count", 0))
        recovery_now = int(last_result.get("al_recovery_selected_count", 0))
        if selected_now > 0:
            appended = _append_extxyz(attempt_output, final_output)
            total_selected += appended
            total_recovery += min(appended, recovery_now)
        per_molecule_targets = _merge_int_maps(
            per_molecule_targets,
            last_result.get("al_per_molecule_targets", {}),
            mode="max",
        )
        per_molecule_selected = _merge_int_maps(
            per_molecule_selected,
            last_result.get("al_per_molecule_selected_counts", {}),
        )
        per_molecule_recovery = _merge_int_maps(
            per_molecule_recovery,
            last_result.get("al_per_molecule_recovery_counts", {}),
        )
        if bool(last_result.get("al_terminated_early", False)):
            terminated_early_any = True
            reason = str(last_result.get("al_termination_reason", ""))
            if reason:
                termination_reasons.append(reason)

    result = dict(last_result)
    result["al_output_extxyz"] = str(final_output)
    result["al_selected_count"] = total_selected
    result["al_recovery_selected_count"] = total_recovery
    result["al_per_molecule_targets"] = per_molecule_targets
    result["al_per_molecule_selected_counts"] = per_molecule_selected
    result["al_per_molecule_recovery_counts"] = per_molecule_recovery
    result["al_terminated_early"] = terminated_early_any
    result["al_termination_reason"] = " | ".join(termination_reasons[-3:])
    result["al_attempts"] = attempts
    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 5: Repeat QM -> train/deploy -> AL -> QM enrichment cycles."
    )
    parser.add_argument(
        "--initial-dataset-extxyz",
        default="",
        help="Optional initial QM-labeled extxyz. If omitted, bootstrap is built from molecule coordinates.",
    )
    parser.add_argument(
        "--bootstrap-input-structure",
        default=str(Path(__file__).resolve().parent / "MgF2.xyz"),
        help="3D coordinate file used to bootstrap initial non-equilibrium geometries.",
    )
    parser.add_argument("--bootstrap-n-structures", type=int, default=200)
    parser.add_argument("--bootstrap-scale-min", type=float, default=0.97)
    parser.add_argument("--bootstrap-scale-max", type=float, default=1.09)
    parser.add_argument("--bootstrap-max-atom-displacement", type=float, default=0.16)
    parser.add_argument("--bootstrap-displacement-attempts", type=int, default=10000)
    parser.add_argument(
        "--al-input-structure",
        default=str(Path(__file__).resolve().parent / "MgF2.xyz"),
        help="Initial structure used to start AL MD in each cycle.",
    )
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument(
        "--workdir",
        "--run-root",
        dest="workdir",
        default=str(Path(__file__).resolve().parent / "cycle_runs"),
        help=(
            "Root directory for all workflow artifacts and resume state "
            "(bootstrap, cycle_XX, final_train, cycle_report.json)."
        ),
    )

    parser.add_argument("--qm-executable-path", required=True)
    parser.add_argument(
        "--qm-simple-input",
        dest="qm_simple_input",
        default="",
        help=(
            "Optional QM simple input line, e.g. "
            "'ENGRAD PBE D4 DEF2-TZVP DEF2/J RIJDX MINIPRINT NOPRINTMOS NoKeepInts NOKEEPDENS CHELPG AIM'. "
            "If omitted, the OpenMLP default is used."
        ),
    )
    parser.add_argument("--qm-calc-type", default="engrad")
    parser.add_argument("--qm-calculator-type", default="orca")
    parser.add_argument("--qm-n-core", type=int, default=24)
    parser.add_argument(
        "--qm-nprocs",
        dest="qm_nprocs",
        type=int,
        default=None,
        help="QM backend nprocs value. Default: --qm-n-core.",
    )
    parser.add_argument(
        "--qm-maxcore",
        dest="qm_maxcore",
        type=int,
        default=2200,
        help="QM backend maxcore value in MB per core.",
    )
    parser.add_argument("--qm-workers-per-job", type=int, default=0)
    parser.add_argument("--qm-validation-json", default="{}")
    parser.add_argument("--qm-scratch-json", default="{}")
    parser.add_argument("--qm-outputs-json", default="{}")
    parser.add_argument("--qm-keep-out-dir", action="store_true")
    parser.add_argument("--qm-grace-minutes", type=float, default=None)
    parser.add_argument(
        "--skip-qm-charges",
        action="store_true",
        help="Skip extra QM charge parsing/calculation arrays such as Hirshfeld/CHELPG/DDEC.",
    )
    parser.add_argument(
        "--qm-use-cohesive-energy",
        action="store_true",
        help="Convert QM total energies to cohesive energies before training.",
    )
    parser.add_argument(
        "--qm-symbols-selfenergy-pair",
        default="",
        help=(
            "Optional JSON string or JSON file path with atomic self energies, "
            "e.g. '{\"Mg\": -1.23, \"F\": -2.34}'. Missing elements are calculated automatically."
        ),
    )
    parser.add_argument(
        "--qm-submit-jobs",
        type=int,
        default=1,
        help="Number of parallel Slurm submissions for each QM step.",
    )
    parser.add_argument(
        "--qm-min-success-fraction",
        type=float,
        default=1.0,
        help=(
            "Minimum fraction of input structures that must be present in QM output before "
            "bootstrap/AL QM can continue. Default: 1.0."
        ),
    )
    parser.add_argument(
        "--qm-slurm-template",
        default="",
        help="Optional Slurm script template for QM submission. If set, QM runs via sbatch.",
    )
    parser.add_argument(
        "--skip-qm-preflight",
        action="store_true",
        help="Skip starting-structure QM preflight before fresh bootstrap.",
    )

    parser.add_argument(
        "--train-config-template",
        default=str(PROJECT_ROOT / "openmlp" / "train" / "full.yaml"),
    )
    parser.add_argument(
        "--final-train-config-template",
        default="",
        help="Required full.yaml template for the final post-cycle training stage.",
    )
    parser.add_argument(
        "--skip-final-train",
        action="store_true",
        help="Skip final post-cycle training stage.",
    )
    parser.add_argument("--train-val-ratio", type=float, default=0.1)
    parser.add_argument("--train-num-models", type=int, default=2)
    parser.add_argument("--train-model-seeds", default="")
    parser.add_argument(
        "--train-cuda-devices",
        default="",
        help="Comma-separated CUDA devices for model-parallel training, e.g. 0,1",
    )
    parser.add_argument("--nequip-command", default="nequip-train")
    parser.add_argument("--nequip-deploy-command", default="nequip-deploy")
    parser.add_argument("--nequip-bin-dir", default="")
    parser.add_argument(
        "--train-slurm-template",
        default="",
        help="Optional Slurm script template for training and AL submission. If set, both run via sbatch.",
    )
    parser.add_argument(
        "--slurm-poll-seconds",
        type=int,
        default=15,
        help="Polling interval while waiting Slurm jobs.",
    )

    parser.add_argument("--al-md-steps", type=int, default=5000)
    parser.add_argument("--al-timestep-fs", type=float, default=1.0)
    parser.add_argument("--al-temperature-k", type=float, default=300.0)
    parser.add_argument(
        "--al-cycle-temp-start-k",
        type=float,
        default=300.0,
        help="Cycle 1 AL temperature (K).",
    )
    parser.add_argument(
        "--al-cycle-temp-step-k",
        type=float,
        default=0.0,
        help="Temperature increment per cycle (K).",
    )
    parser.add_argument(
        "--al-cycle-temp-max-k",
        type=float,
        default=300.0,
        help="Maximum AL temperature cap (K).",
    )
    parser.add_argument("--al-friction", type=float, default=0.02)
    parser.add_argument("--al-energy-eval-interval", type=int, default=20)
    parser.add_argument("--al-structure-check-interval", type=int, default=20)
    parser.add_argument("--al-min-interatomic-distance", type=float, default=0.6)
    parser.add_argument("--al-max-distance-scale", type=float, default=2.5)
    parser.add_argument("--al-initial-bond-cutoff-scale", type=float, default=1.25)
    parser.add_argument("--al-bond-break-scale", type=float, default=2.0)
    parser.add_argument("--al-h-bond-break-scale", type=float, default=1.6)
    parser.add_argument("--al-recovery-stride-steps", type=int, default=10)
    parser.add_argument("--al-threshold-warmup-steps", type=int, default=500)
    parser.add_argument("--al-target-conformers", type=int, default=50)
    parser.add_argument(
        "--al-max-attempts",
        type=int,
        default=200,
        help="Max retries for AL reruns with new RNG seeds to reach target conformers.",
    )
    parser.add_argument("--al-rng-seed", type=int, default=123)
    parser.add_argument("--al-device", default="cuda")
    return parser.parse_args()


def _parse_seed_list(seed_text: str) -> List[int]:
    if not seed_text.strip():
        return []
    return [int(value.strip()) for value in seed_text.split(",") if value.strip()]


def _parse_symbols_selfenergy_arg(raw: str) -> Dict[str, float]:
    text = (raw or "").strip()
    if not text:
        return {}
    path = Path(text).expanduser()
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = json.loads(text)
    if not isinstance(data, dict) or not data:
        raise ValueError("Self-energy map must be a non-empty JSON mapping.")
    return {str(k): float(v) for k, v in data.items()}


def _collect_qm_gbw_source_dirs(workdir: Path, current_qm_workdir: Path) -> List[str]:
    sources: List[Path] = []
    preflight_qm = workdir / "preflight_qm" / "qm"
    if preflight_qm.exists():
        sources.append(preflight_qm.resolve())

    bootstrap_qm = workdir / "bootstrap" / "qm"
    if bootstrap_qm.exists():
        sources.append(bootstrap_qm.resolve())

    cycles_root = workdir
    for cycle_qm in sorted(cycles_root.glob("cycle_*/qm")):
        resolved = cycle_qm.resolve()
        if resolved == current_qm_workdir.resolve():
            continue
        sources.append(resolved)

    unique: List[str] = []
    seen = set()
    for path in sources:
        p = str(path)
        if p in seen:
            continue
        seen.add(p)
        unique.append(p)
    return unique


def _assert_not_preflight_dataset(dataset_path: Path) -> None:
    resolved = dataset_path.resolve()
    parts = resolved.parts
    for idx in range(len(parts) - 1):
        if parts[idx] == "preflight_qm" and parts[idx + 1] == "qm":
            raise RuntimeError(
                "Refusing to use QM preflight output as a training dataset: "
                f"{resolved}. Preflight QM is only for checking starting structures "
                "and preparing GBW files."
            )


def _load_cached_self_energies(
    cache_path: Path,
    calc_type: str,
    simple_input: str,
    qm_nprocs: int,
    qm_maxcore: int,
) -> Dict[str, float]:
    if not cache_path.exists():
        return {}
    cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
    if (
        str(cache_data.get("calc_type", "")) != str(calc_type)
        or str(cache_data.get("qm_simple_input", "")) != str(simple_input)
        or int(cache_data.get("qm_nprocs", int(qm_nprocs)) or 0) != int(qm_nprocs)
        or int(cache_data.get("qm_maxcore", 2200) or 2200) != int(qm_maxcore)
    ):
        return {}
    return {
        str(symbol): float(value)
        for symbol, value in (cache_data.get("self_energies", {}) or {}).items()
    }


def _ensure_atomic_self_energies_for_workflow(
    qm_output_extxyz: Path,
    workdir: Path,
    args,
    qm_python_path: str,
    existing_self_energies: Dict[str, float],
) -> Dict[str, float]:
    elements = detect_elements(qm_output_extxyz)
    simple_input = args.qm_simple_input.strip() or default_qm_simple_input(args.qm_calc_type)
    self_energy_dir = workdir / "atomic_self_energies"
    output_json = self_energy_dir / "atomic_self_energies.json"
    merged_self_energies = _load_cached_self_energies(
        cache_path=output_json,
        calc_type=args.qm_calc_type,
        simple_input=simple_input,
        qm_nprocs=args.qm_nprocs,
        qm_maxcore=args.qm_maxcore,
    )
    merged_self_energies.update(
        {
            str(symbol): float(value)
            for symbol, value in (existing_self_energies or {}).items()
        }
    )
    missing = [symbol for symbol in elements if symbol not in merged_self_energies]
    if not missing:
        print(f"Using cached atomic self energies: {output_json}")
        return {symbol: float(merged_self_energies[symbol]) for symbol in elements}

    print(
        "Atomic self energies missing for cohesive energy: "
        + ", ".join(missing)
        + ". Calculating with configured ORCA level."
    )

    if args.qm_slurm_template.strip():
        qm_template = Path(args.qm_slurm_template).resolve()
        if not qm_template.exists():
            raise FileNotFoundError(f"QM Slurm template not found: {qm_template}")
        self_energy_dir.mkdir(parents=True, exist_ok=True)
        runner_script = PROJECT_ROOT / "openmlp" / "qm_calc" / "atomic_self_energies.py"
        marker_path = self_energy_dir / "atomic_self_energies.ok"
        fail_marker_path = self_energy_dir / "atomic_self_energies.fail"
        log_path = self_energy_dir / "atomic_self_energies.log"
        for marker in (marker_path, fail_marker_path):
            if marker.exists():
                marker.unlink()
        existing_json = json.dumps(merged_self_energies, sort_keys=True)
        cmd = (
            f"cd {shlex.quote(str(self_energy_dir))}\n"
            f"{shlex.quote(str(qm_python_path))} {shlex.quote(str(runner_script))} "
            f"-extxyz_path {shlex.quote(str(qm_output_extxyz))} "
            f"-qm_executable_path {shlex.quote(str(args.qm_executable_path))} "
            f"-calc_type {shlex.quote(str(args.qm_calc_type))} "
            f"-n_core {int(args.qm_n_core)} "
            f"-qm_nprocs {int(args.qm_nprocs)} "
            f"-qm_maxcore {int(args.qm_maxcore)} "
            f"-output_json {shlex.quote(str(output_json))} "
            f"-qm_simple_input {shlex.quote(str(simple_input))} "
            f"-existing_self_energies {shlex.quote(existing_json)} "
            f"> {shlex.quote(str(log_path))} 2>&1\n"
            "rc=$?\n"
            "if [ \"$rc\" -eq 0 ]; then\n"
            f"  touch {shlex.quote(str(marker_path))}\n"
            "else\n"
            f"  touch {shlex.quote(str(fail_marker_path))}\n"
            "fi\n"
            "exit \"$rc\""
        )
        job_script = _build_slurm_script(
            template_path=qm_template,
            out_path=self_energy_dir / "submit_atomic_self_energies.sh",
            command=cmd,
            job_name="openmlp_atomic_self_energies",
            workdir=self_energy_dir,
        )
        job_id = _submit_sbatch(job_script, self_energy_dir)
        _wait_for_jobs([job_id], args.slurm_poll_seconds)
        if not marker_path.exists():
            raise RuntimeError(
                "Atomic self-energy Slurm job failed. "
                f"Check log: {log_path}"
            )
        result_data = json.loads(output_json.read_text(encoding="utf-8"))
        merged_self_energies = {
            str(symbol): float(value)
            for symbol, value in (result_data.get("self_energies", {}) or {}).items()
        }
    else:
        merged_self_energies = ensure_atomic_self_energies(
            qm_output_extxyz=qm_output_extxyz,
            workdir=workdir,
            qm_executable_path=args.qm_executable_path,
            calc_type=args.qm_calc_type,
            n_core=args.qm_n_core,
            qm_simple_input=simple_input,
            qm_nprocs=args.qm_nprocs,
            qm_maxcore=args.qm_maxcore,
            existing_self_energies=merged_self_energies,
        )

    missing_after = [symbol for symbol in elements if symbol not in merged_self_energies]
    if missing_after:
        raise RuntimeError(
            "Could not resolve atomic self energies for: "
            + ", ".join(missing_after)
        )
    return {symbol: float(merged_self_energies[symbol]) for symbol in elements}


def main():
    args = parse_args()
    if args.qm_grace_minutes is not None and not (0 <= args.qm_grace_minutes < float("inf")):
        raise ValueError("--qm-grace-minutes must be finite and >= 0")
    if args.cycles < 1:
        raise ValueError("--cycles must be >= 1")
    if args.qm_submit_jobs < 1:
        raise ValueError("--qm-submit-jobs must be >= 1")
    args.qm_min_success_fraction = _parse_success_fraction(
        args.qm_min_success_fraction,
        "--qm-min-success-fraction",
    )
    if args.qm_n_core < 1:
        raise ValueError("--qm-n-core must be >= 1")
    if args.qm_nprocs is None:
        args.qm_nprocs = args.qm_n_core
    if args.qm_nprocs < 1:
        raise ValueError("--qm-nprocs must be >= 1")
    if args.qm_maxcore < 1:
        raise ValueError("--qm-maxcore must be >= 1")
    if args.qm_workers_per_job < 0:
        raise ValueError("--qm-workers-per-job must be >= 0")
    if args.qm_workers_per_job and args.qm_workers_per_job * args.qm_nprocs > args.qm_n_core:
        raise ValueError(
            "--qm-workers-per-job * --qm-nprocs must not exceed --qm-n-core"
        )
    for option_name in ("qm_validation_json", "qm_scratch_json", "qm_outputs_json"):
        value = json.loads(getattr(args, option_name) or "{}")
        if not isinstance(value, dict):
            raise ValueError(f"--{option_name.replace('_', '-')} must contain a JSON object")
    if not args.skip_final_train and not args.final_train_config_template.strip():
        raise ValueError(
            "--final-train-config-template is required unless --skip-final-train is set."
        )
    qm_symbols_selfenergy_pair = _parse_symbols_selfenergy_arg(args.qm_symbols_selfenergy_pair)
    if args.qm_use_cohesive_energy and qm_symbols_selfenergy_pair:
        print("Cohesive energy mode: using provided atomic self energies as overrides.")
    elif args.qm_use_cohesive_energy:
        print("Cohesive energy mode: atomic self energies will be calculated automatically.")
    qm_python_path = _resolve_python_executable(args.nequip_bin_dir)
    print(f"Compute python: {qm_python_path}")

    al_input_structure = Path(args.al_input_structure).resolve()
    if not al_input_structure.exists():
        raise FileNotFoundError(f"AL input structure not found: {al_input_structure}")

    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    report_path = workdir / "cycle_report.json"

    # Resume automatically if an existing cycle report is found.
    cycle_reports = []
    if report_path.exists():
        existing_report = json.loads(report_path.read_text(encoding="utf-8"))
        if isinstance(existing_report, list):
            bootstrap_report = {"source": "resume_legacy_report"}
            cycle_reports = existing_report
            current_dataset_str = cycle_reports[-1]["enriched_dataset_out"] if cycle_reports else ""
        else:
            bootstrap_report = existing_report.get("bootstrap", {"source": "resume"})
            cycle_reports = existing_report.get("cycles", [])
            current_dataset_str = existing_report.get("final_dataset", "")
            if not current_dataset_str and cycle_reports:
                current_dataset_str = cycle_reports[-1].get("enriched_dataset_out", "")

        if not current_dataset_str:
            raise RuntimeError(
                f"Found existing report but could not resolve dataset to resume from: {report_path}"
            )
        current_dataset = Path(current_dataset_str).resolve()
        if not current_dataset.exists():
            raise FileNotFoundError(f"Resume dataset from report does not exist: {current_dataset}")
        print("Resume mode: enabled")
        print("Resume dataset:", current_dataset)
        print(f"Completed cycles in report: {len(cycle_reports)}")
    else:
        if args.initial_dataset_extxyz.strip():
            initial_dataset = Path(args.initial_dataset_extxyz).resolve()
            if not initial_dataset.exists():
                raise FileNotFoundError(f"Initial dataset not found: {initial_dataset}")
            current_dataset = initial_dataset
            bootstrap_report = {
                "source": "provided_initial_dataset",
                "initial_dataset": str(initial_dataset),
            }
        else:
            bootstrap_input = Path(args.bootstrap_input_structure).resolve()
            if not bootstrap_input.exists():
                raise FileNotFoundError(f"Bootstrap input structure not found: {bootstrap_input}")
            bootstrap_dir = workdir / "bootstrap"
            bootstrap_qm_dir = bootstrap_dir / "qm"
            preflight_report_path = None
            bootstrap_non_eq_path = bootstrap_dir / "non_eq_geometries.extxyz"
            if not bootstrap_non_eq_path.exists():
                if not args.skip_qm_preflight:
                    preflight_report_path, _ = _run_qm_preflight_slurm(
                        bootstrap_input=bootstrap_input, workdir=workdir,
                        args=args, qm_python_path=qm_python_path,
                    )
                if bootstrap_qm_dir.exists() and any(bootstrap_qm_dir.glob("*.extxyz")):
                    raise RuntimeError("Bootstrap QM outputs exist but the original non_eq_geometries.extxyz is missing; restore that input before resuming.")
                non_equilibrium_node({
                    "input_structure": str(bootstrap_input),
                    "output_structures": str(bootstrap_non_eq_path),
                    "n_structures": args.bootstrap_n_structures,
                    "scale_min": args.bootstrap_scale_min,
                    "scale_max": args.bootstrap_scale_max,
                    "max_atom_displacement": args.bootstrap_max_atom_displacement,
                    "displacement_attempts": args.bootstrap_displacement_attempts,
                })
            bootstrap_non_eq = {"generated_count": len(_read_atoms(bootstrap_non_eq_path))}
            if args.qm_slurm_template.strip():
                qm_template = Path(args.qm_slurm_template).resolve()
                if not qm_template.exists():
                    raise FileNotFoundError(f"QM Slurm template not found: {qm_template}")
                bootstrap_gbw_sources = _collect_qm_gbw_source_dirs(
                    workdir=workdir,
                    current_qm_workdir=bootstrap_qm_dir,
                )
                qm_out_extxyz, _ = _run_qm_slurm(
                    qm_input_extxyz=bootstrap_non_eq_path,
                    qm_workdir=bootstrap_qm_dir,
                    qm_template=qm_template,
                    qm_submit_jobs=args.qm_submit_jobs,
                    qm_calc_type=args.qm_calc_type,
                    qm_calculator_type=args.qm_calculator_type,
                    qm_executable_path=args.qm_executable_path,
                    qm_simple_input=args.qm_simple_input,
                    qm_python_path=qm_python_path,
                    qm_n_core=args.qm_n_core,
                    qm_nprocs=args.qm_nprocs,
                    qm_maxcore=args.qm_maxcore,
                    qm_calculate_charges=not args.skip_qm_charges,
                    poll_seconds=args.slurm_poll_seconds,
                    qm_initial_gbw_source_dirs=bootstrap_gbw_sources,
                    qm_min_success_fraction=args.qm_min_success_fraction,
                    qm_grace_minutes=args.qm_grace_minutes,
                    keep_qm_out_dir=args.qm_keep_out_dir,
                    qm_workers_per_job=args.qm_workers_per_job,
                    qm_validation_json=args.qm_validation_json,
                    qm_scratch_json=args.qm_scratch_json,
                    qm_outputs_json=args.qm_outputs_json,
                )
                current_dataset = qm_out_extxyz.resolve()
                if args.qm_use_cohesive_energy:
                    qm_symbols_selfenergy_pair = _ensure_atomic_self_energies_for_workflow(
                        qm_output_extxyz=current_dataset,
                        workdir=workdir,
                        args=args,
                        qm_python_path=qm_python_path,
                        existing_self_energies=qm_symbols_selfenergy_pair,
                    )
                    current_dataset = apply_cohesive_energy(
                        qm_output_extxyz=current_dataset,
                        workdir=bootstrap_qm_dir,
                        symbols_selfenergy_pair=qm_symbols_selfenergy_pair,
                        qm_python_path=qm_python_path,
                    ).resolve()
            else:
                bootstrap_qm = qm_calculation_node(
                    {
                        "qm_input_extxyz": str(bootstrap_non_eq_path),
                        "qm_executable_path": args.qm_executable_path,
                        "qm_simple_input": args.qm_simple_input,
                        "qm_python_path": qm_python_path,
                        "qm_calc_type": args.qm_calc_type,
                        "qm_calculator_type": args.qm_calculator_type,
                        "qm_n_core": args.qm_n_core,
                        "qm_nprocs": args.qm_nprocs,
                        "qm_maxcore": args.qm_maxcore,
                        "qm_workers_per_job": args.qm_workers_per_job,
                        "qm_validation_config": json.loads(args.qm_validation_json or "{}"),
                        "qm_scratch_config": json.loads(args.qm_scratch_json or "{}"),
                        "qm_outputs_config": json.loads(args.qm_outputs_json or "{}"),
                        "qm_keep_out_dir": args.qm_keep_out_dir,
                        "qm_calculate_charges": not args.skip_qm_charges,
                        "qm_min_success_fraction": args.qm_min_success_fraction,
                        "qm_use_cohesive_energy": args.qm_use_cohesive_energy,
                        "qm_symbols_selfenergy_pair": qm_symbols_selfenergy_pair,
                        "qm_atomic_self_energy_workdir": str(workdir),
                        "qm_initial_gbw_source_dirs": _collect_qm_gbw_source_dirs(
                            workdir=workdir,
                            current_qm_workdir=bootstrap_qm_dir,
                        ),
                        "qm_workdir": str(bootstrap_qm_dir),
                    }
                )
                current_dataset = Path(bootstrap_qm["qm_output_extxyz"]).resolve()
            bootstrap_report = {
                "source": "bootstrap_from_structure",
                "bootstrap_input_structure": str(bootstrap_input),
                "bootstrap_non_eq_extxyz": str(bootstrap_non_eq_path),
                "bootstrap_non_eq_count": int(bootstrap_non_eq.get("generated_count", 0)),
                "bootstrap_qm_dataset": str(current_dataset),
            }
            if preflight_report_path is not None:
                bootstrap_report["preflight_qm_report"] = str(preflight_report_path)
        print("Bootstrap:", bootstrap_report["source"])
        print("Start dataset:", current_dataset)

    model_seeds = _parse_seed_list(args.train_model_seeds)
    start_cycle = len(cycle_reports) + 1
    if start_cycle > args.cycles:
        print(
            f"Nothing to run: report already has {len(cycle_reports)} cycles and requested cycles={args.cycles}."
        )
        print(f"Final dataset: {current_dataset}")
        print("Continuing to final training stage.")

    for cycle_idx in range(start_cycle, args.cycles + 1):
        cycle_dir = workdir / f"cycle_{cycle_idx:02d}"
        cycle_dir.mkdir(parents=True, exist_ok=True)
        cycle_state_path = cycle_dir / "cycle_state.json"
        cycle_state = _load_json(cycle_state_path)
        print(f"\n=== Cycle {cycle_idx}/{args.cycles} ===")
        print(f"Dataset: {current_dataset}")
        _assert_not_preflight_dataset(current_dataset)
        cycle_temperature_k = min(
            args.al_cycle_temp_start_k + (cycle_idx - 1) * args.al_cycle_temp_step_k,
            args.al_cycle_temp_max_k,
        )
        print(f"Cycle AL temperature: {cycle_temperature_k:.1f} K")
        cycle_state.setdefault("cycle", cycle_idx)
        cycle_state.setdefault("train_dataset_in", str(current_dataset))
        cycle_state.setdefault("stage", "start")
        cycle_state["al_temperature_k"] = cycle_temperature_k

        # Stage 1: train/deploy
        if cycle_state["stage"] in {"start"}:
            if args.train_slurm_template.strip():
                combined_result = _run_train_deploy_al_single_slurm(
                    dataset_path=current_dataset,
                    cycle_dir=cycle_dir,
                    al_input_structure=al_input_structure,
                    args=args,
                    model_seeds=model_seeds,
                    compute_python_path=qm_python_path,
                    cycle_temperature_k=cycle_temperature_k,
                    cycle_idx=cycle_idx,
                )
                deployed_models = combined_result.get("deployed_model_paths", [])
                al_result = combined_result.get("al_result", {})
                selected_count = int(al_result.get("al_selected_count", 0))
                if selected_count < 1:
                    raise RuntimeError(f"Cycle {cycle_idx}: AL produced no conformers for QM.")
                al_selected_path = Path(
                    al_result.get(
                        "al_output_extxyz",
                        str(cycle_dir / "al" / "al_selected_non_eq_geoms.extxyz"),
                    )
                ).resolve()
                cycle_state["deployed_models"] = deployed_models
                cycle_state["al_selected_path"] = str(al_selected_path)
                cycle_state["al_selected_count"] = selected_count
                cycle_state["al_recovery_selected_count"] = int(
                    al_result.get("al_recovery_selected_count", 0)
                )
                cycle_state["al_terminated_early"] = bool(
                    al_result.get("al_terminated_early", False)
                )
                cycle_state["al_termination_reason"] = str(
                    al_result.get("al_termination_reason", "")
                )
                al_summary_csv = _write_al_selection_summary_csv(
                    cycle_dir=cycle_dir,
                    al_result=al_result,
                    al_input_structure=al_input_structure,
                    target_conformers=args.al_target_conformers,
                )
                cycle_state["al_selection_summary_csv"] = str(al_summary_csv)
                cycle_state["stage"] = "al_done"
                _save_json(cycle_state_path, cycle_state)
            else:
                train_workdir = cycle_dir / "train"
                train_result = train_nequip_node(
                    {
                        "train_dataset_extxyz": str(current_dataset),
                        "train_config_template": args.train_config_template,
                        "train_config_path": str(train_workdir / "full.auto.yaml"),
                        "train_workdir": str(train_workdir),
                        "train_val_ratio": args.train_val_ratio,
                        "train_num_models": args.train_num_models,
                        "train_model_seeds": model_seeds if model_seeds else None,
                        "train_cuda_devices": args.train_cuda_devices,
                        "nequip_bin_dir": args.nequip_bin_dir,
                        "nequip_command": args.nequip_command,
                        "nequip_deploy_command": args.nequip_deploy_command,
                        "train_run": True,
                        "deploy_run": True,
                    }
                )
            if not args.train_slurm_template.strip():
                deployed_models = train_result.get("deployed_model_paths", [])
                if len(deployed_models) < 2:
                    raise RuntimeError("Training/deploy did not produce two deployed models required for AL.")
                cycle_state["deployed_models"] = deployed_models
                cycle_state["stage"] = "train_done"
                _save_json(cycle_state_path, cycle_state)
        else:
            deployed_models = cycle_state.get("deployed_models", [])
            if len(deployed_models) < 2:
                raise RuntimeError(
                    f"Cycle {cycle_idx} resume state is missing deployed models: {cycle_state_path}"
                )

        # Stage 2: active learning
        if cycle_state["stage"] in {"train_done"}:
            if args.train_slurm_template.strip():
                al_result = _run_al_slurm(
                    cycle_dir=cycle_dir,
                    al_input_structure=al_input_structure,
                    deployed_models=deployed_models,
                    args=args,
                    compute_python_path=qm_python_path,
                    cycle_temperature_k=cycle_temperature_k,
                    cycle_idx=cycle_idx,
                )
                al_selected_path = Path(
                    al_result.get("al_output_extxyz", str(cycle_dir / "al" / "al_selected_non_eq_geoms.extxyz"))
                ).resolve()
            else:
                al_result = _run_al_until_target_local(
                    cycle_dir=cycle_dir,
                    al_input_structure=al_input_structure,
                    deployed_models=deployed_models,
                    args=args,
                    cycle_temperature_k=cycle_temperature_k,
                    cycle_idx=cycle_idx,
                )
                al_selected_path = Path(
                    al_result.get("al_output_extxyz", str(cycle_dir / "al" / "al_selected_non_eq_geoms.extxyz"))
                ).resolve()
            selected_count = int(al_result.get("al_selected_count", 0))
            if selected_count < 1:
                raise RuntimeError(f"Cycle {cycle_idx}: AL produced no conformers for QM.")
            cycle_state["al_selected_path"] = str(al_selected_path)
            cycle_state["al_selected_count"] = selected_count
            cycle_state["al_recovery_selected_count"] = int(
                al_result.get("al_recovery_selected_count", 0)
            )
            cycle_state["al_terminated_early"] = bool(al_result.get("al_terminated_early", False))
            cycle_state["al_termination_reason"] = str(al_result.get("al_termination_reason", ""))
            al_summary_csv = _write_al_selection_summary_csv(
                cycle_dir=cycle_dir,
                al_result=al_result,
                al_input_structure=al_input_structure,
                target_conformers=args.al_target_conformers,
            )
            cycle_state["al_selection_summary_csv"] = str(al_summary_csv)
            cycle_state["stage"] = "al_done"
            _save_json(cycle_state_path, cycle_state)

        # Stage 3: QM for AL-selected frames
        if cycle_state["stage"] in {"al_done"}:
            al_selected_path = Path(cycle_state["al_selected_path"]).resolve()
            _ensure_al_cycle_labels(al_selected_path, cycle_idx)
            qm_workdir = cycle_dir / "qm"
            qm_gbw_sources = _collect_qm_gbw_source_dirs(workdir=workdir, current_qm_workdir=qm_workdir)
            if args.qm_slurm_template.strip():
                qm_template = Path(args.qm_slurm_template).resolve()
                if not qm_template.exists():
                    raise FileNotFoundError(f"QM Slurm template not found: {qm_template}")
                qm_extxyz_path, _ = _run_qm_slurm(
                    qm_input_extxyz=al_selected_path,
                    qm_workdir=qm_workdir,
                    qm_template=qm_template,
                    qm_submit_jobs=args.qm_submit_jobs,
                    qm_calc_type=args.qm_calc_type,
                    qm_calculator_type=args.qm_calculator_type,
                    qm_executable_path=args.qm_executable_path,
                    qm_simple_input=args.qm_simple_input,
                    qm_python_path=qm_python_path,
                    qm_n_core=args.qm_n_core,
                    qm_nprocs=args.qm_nprocs,
                    qm_maxcore=args.qm_maxcore,
                    qm_calculate_charges=not args.skip_qm_charges,
                    poll_seconds=args.slurm_poll_seconds,
                    qm_initial_gbw_source_dirs=qm_gbw_sources,
                    qm_min_success_fraction=args.qm_min_success_fraction,
                    qm_grace_minutes=args.qm_grace_minutes,
                    keep_qm_out_dir=args.qm_keep_out_dir,
                    qm_workers_per_job=args.qm_workers_per_job,
                    qm_validation_json=args.qm_validation_json,
                    qm_scratch_json=args.qm_scratch_json,
                    qm_outputs_json=args.qm_outputs_json,
                )
                if args.qm_use_cohesive_energy:
                    qm_symbols_selfenergy_pair = _ensure_atomic_self_energies_for_workflow(
                        qm_output_extxyz=qm_extxyz_path,
                        workdir=workdir,
                        args=args,
                        qm_python_path=qm_python_path,
                        existing_self_energies=qm_symbols_selfenergy_pair,
                    )
                    qm_extxyz_path = apply_cohesive_energy(
                        qm_output_extxyz=qm_extxyz_path,
                        workdir=qm_workdir,
                        symbols_selfenergy_pair=qm_symbols_selfenergy_pair,
                        qm_python_path=qm_python_path,
                    ).resolve()
            else:
                qm_result = qm_calculation_node(
                    {
                        "qm_input_extxyz": str(al_selected_path),
                        "qm_executable_path": args.qm_executable_path,
                        "qm_simple_input": args.qm_simple_input,
                        "qm_python_path": qm_python_path,
                        "qm_calc_type": args.qm_calc_type,
                        "qm_calculator_type": args.qm_calculator_type,
                        "qm_n_core": args.qm_n_core,
                        "qm_nprocs": args.qm_nprocs,
                        "qm_maxcore": args.qm_maxcore,
                        "qm_workers_per_job": args.qm_workers_per_job,
                        "qm_validation_config": json.loads(args.qm_validation_json or "{}"),
                        "qm_scratch_config": json.loads(args.qm_scratch_json or "{}"),
                        "qm_outputs_config": json.loads(args.qm_outputs_json or "{}"),
                        "qm_keep_out_dir": args.qm_keep_out_dir,
                        "qm_calculate_charges": not args.skip_qm_charges,
                        "qm_min_success_fraction": args.qm_min_success_fraction,
                        "qm_use_cohesive_energy": args.qm_use_cohesive_energy,
                        "qm_symbols_selfenergy_pair": qm_symbols_selfenergy_pair,
                        "qm_atomic_self_energy_workdir": str(workdir),
                        "qm_initial_gbw_source_dirs": qm_gbw_sources,
                        "qm_workdir": str(qm_workdir),
                    }
                )
                qm_extxyz_path = Path(qm_result["qm_output_extxyz"]).resolve()
            cycle_state["qm_output_extxyz"] = str(qm_extxyz_path)
            cycle_state["stage"] = "qm_done"
            _save_json(cycle_state_path, cycle_state)
        else:
            qm_extxyz_path = Path(cycle_state["qm_output_extxyz"]).resolve()

        # Stage 4: enrich dataset
        if cycle_state["stage"] in {"qm_done"}:
            enriched_path = cycle_dir / f"enriched_dataset_cycle_{cycle_idx:02d}.extxyz"
            total_structures = _merge_extxyz([current_dataset, qm_extxyz_path], enriched_path)
            cycle_state["enriched_dataset_out"] = str(enriched_path)
            cycle_state["enriched_total_structures"] = total_structures
            cycle_state["stage"] = "enrich_done"
            _save_json(cycle_state_path, cycle_state)
            current_dataset = enriched_path
        else:
            enriched_path = Path(cycle_state["enriched_dataset_out"]).resolve()
            total_structures = int(cycle_state["enriched_total_structures"])
            current_dataset = enriched_path

        cycle_report = {
            "cycle": cycle_idx,
            "train_dataset_in": cycle_state["train_dataset_in"],
            "deployed_models": cycle_state["deployed_models"],
            "al_selected_count": int(cycle_state["al_selected_count"]),
            "al_recovery_selected_count": int(cycle_state.get("al_recovery_selected_count", 0)),
            "al_terminated_early": bool(cycle_state.get("al_terminated_early", False)),
            "al_termination_reason": str(cycle_state.get("al_termination_reason", "")),
            "al_selection_summary_csv": str(cycle_state.get("al_selection_summary_csv", "")),
            "qm_output_extxyz": cycle_state["qm_output_extxyz"],
            "enriched_dataset_out": cycle_state["enriched_dataset_out"],
            "enriched_total_structures": int(cycle_state["enriched_total_structures"]),
            "al_temperature_k": float(cycle_state.get("al_temperature_k", cycle_temperature_k)),
        }
        cycle_reports.append(cycle_report)
        print(
            f"Cycle {cycle_idx} done: selected={cycle_report['al_selected_count']}, "
            f"recovery={cycle_report['al_recovery_selected_count']}, "
            f"enriched_total={total_structures}"
        )

    final_train_report = {}
    if args.skip_final_train:
        final_train_report = {"status": "skipped"}
    else:
        final_train_dir = workdir / "final_train"
        final_train_dir.mkdir(parents=True, exist_ok=True)
        final_train_state_path = final_train_dir / "final_train_state.json"
        final_train_state = _load_json(final_train_state_path)
        final_train_state.setdefault("stage", "start")
        final_train_state["dataset_in"] = str(current_dataset)
        final_train_state["config_template"] = str(Path(args.final_train_config_template).resolve())
        _assert_not_preflight_dataset(current_dataset)

        if final_train_state["stage"] in {"start"}:
            print("\n=== Final Train Stage ===")
            print(f"Final train dataset: {current_dataset}")
            if args.train_slurm_template.strip():
                final_args = argparse.Namespace(**vars(args))
                final_args.train_config_template = str(Path(args.final_train_config_template).resolve())
                final_args.train_num_models = 1
                train_result = _train_deploy_slurm(
                    dataset_path=current_dataset,
                    cycle_dir=final_train_dir,
                    args=final_args,
                    model_seeds=[],
                )
            else:
                train_workdir = final_train_dir / "train"
                train_result = train_nequip_node(
                    {
                        "train_dataset_extxyz": str(current_dataset),
                        "train_config_template": str(Path(args.final_train_config_template).resolve()),
                        "train_config_path": str(train_workdir / "full.final.auto.yaml"),
                        "train_workdir": str(train_workdir),
                        "train_val_ratio": args.train_val_ratio,
                        "train_num_models": 1,
                        "train_model_seeds": None,
                        "train_cuda_devices": args.train_cuda_devices,
                        "nequip_bin_dir": args.nequip_bin_dir,
                        "nequip_command": args.nequip_command,
                        "nequip_deploy_command": args.nequip_deploy_command,
                        "train_run": True,
                        "deploy_run": True,
                    }
                )
            final_train_state["deployed_models"] = train_result.get("deployed_model_paths", [])
            final_train_state["train_model_run_dirs"] = train_result.get("train_model_run_dirs", [])
            final_train_state["train_model_log_paths"] = train_result.get("train_model_log_paths", [])
            final_train_state["stage"] = "done"
            _save_json(final_train_state_path, final_train_state)

        final_train_report = {
            "status": "done",
            "dataset_in": final_train_state.get("dataset_in", str(current_dataset)),
            "config_template": final_train_state.get(
                "config_template", str(Path(args.final_train_config_template).resolve())
            ),
            "deployed_models": final_train_state.get("deployed_models", []),
            "train_model_run_dirs": final_train_state.get("train_model_run_dirs", []),
            "train_model_log_paths": final_train_state.get("train_model_log_paths", []),
        }

    final_report = {
        "bootstrap": bootstrap_report,
        "cycles": cycle_reports,
        "final_dataset": str(current_dataset),
        "final_train": final_train_report,
    }
    report_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print("\n=== Completed all cycles ===")
    print(f"Final dataset: {current_dataset}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
