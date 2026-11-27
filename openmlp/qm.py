from pathlib import Path
import shutil
import subprocess
import json
from typing import Dict, Iterable, Optional

from ase import Atoms
from ase.io import read

from openmlp.qm_calc.atomic_self_energies import (
    calculate_atomic_self_energies_for_extxyz,
    default_qm_simple_input,
    detect_elements,
)
from openmlp.qm_calc.cohesive_energies import convert_extxyz_to_cohesive_energy
from openmlp.state import PipelineState
from openmlp.qm_resume import guarded_qm, prepare_qm_resume


def apply_cohesive_energy(
    qm_output_extxyz: Path,
    workdir: Path,
    symbols_selfenergy_pair: Dict[str, float],
    qm_python_path: str = "python",
) -> Path:
    if not isinstance(symbols_selfenergy_pair, dict) or not symbols_selfenergy_pair:
        raise ValueError("symbols_selfenergy_pair must be a non-empty mapping for cohesive energy.")

    cohesive_out = (workdir / f"cohesive_{qm_output_extxyz.name}").resolve()
    return convert_extxyz_to_cohesive_energy(
        extxyz_path=qm_output_extxyz,
        output_path=cohesive_out,
        symbols_selfenergy_pair=symbols_selfenergy_pair,
        per_atom=False,
    )


def ensure_atomic_self_energies(
    qm_output_extxyz: Path,
    workdir: Path,
    qm_executable_path: str,
    calc_type: str,
    n_core: int,
    qm_simple_input: str = "",
    qm_nprocs: Optional[int] = None,
    qm_maxcore: int = 2200,
    existing_self_energies: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Return isolated-atom self energies for all elements in an extxyz file.

    User-provided values are treated as overrides; missing elements are calculated
    with the same ORCA settings used for the molecular QM step.
    """
    workdir = Path(workdir).resolve()
    self_energy_dir = workdir / "atomic_self_energies"
    cache_path = self_energy_dir / "atomic_self_energies.json"
    elements = detect_elements(Path(qm_output_extxyz).resolve())
    simple_input = qm_simple_input.strip() or default_qm_simple_input(calc_type)
    resolved_qm_nprocs = int(qm_nprocs) if qm_nprocs is not None else int(n_core)

    cached_self_energies: Dict[str, float] = {}
    if cache_path.exists():
        cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            str(cache_data.get("calc_type", "")) == str(calc_type)
            and str(cache_data.get("qm_simple_input", "")) == simple_input
            and int(cache_data.get("qm_nprocs", int(n_core)) or 0) == resolved_qm_nprocs
            and int(cache_data.get("qm_maxcore", 2200) or 2200) == int(qm_maxcore)
        ):
            cached_self_energies = {
                str(symbol): float(value)
                for symbol, value in (cache_data.get("self_energies", {}) or {}).items()
            }

    merged_self_energies = dict(cached_self_energies)
    merged_self_energies.update(
        {
            str(symbol): float(value)
            for symbol, value in (existing_self_energies or {}).items()
        }
    )
    missing = [symbol for symbol in elements if symbol not in merged_self_energies]
    if missing:
        print(
            "Calculating atomic self energies for cohesive energy: "
            + ", ".join(missing)
        )
        result = calculate_atomic_self_energies_for_extxyz(
            extxyz_path=Path(qm_output_extxyz).resolve(),
            workdir=self_energy_dir,
            qm_executable_path=qm_executable_path,
            calc_type=calc_type,
            n_core=n_core,
            qm_simple_input=simple_input,
            qm_nprocs=resolved_qm_nprocs,
            qm_maxcore=qm_maxcore,
            existing_self_energies=merged_self_energies,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        merged_self_energies = {
            str(symbol): float(value)
            for symbol, value in result.get("self_energies", {}).items()
        }
    else:
        print(f"Using cached atomic self energies: {cache_path}")

    return {symbol: float(merged_self_energies[symbol]) for symbol in elements}


def seed_initial_gbw_files(
    qm_input_name: str,
    calc_type: str,
    qm_workdir: Path,
    source_dirs: Iterable[str],
) -> int:
    run_dir = (qm_workdir / f"run_{calc_type}_{Path(qm_input_name).stem}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    moved = 0
    for source in source_dirs:
        if not source:
            continue
        source_dir = Path(source).resolve()
        if not source_dir.exists() or not source_dir.is_dir():
            continue
        for gbw_path in sorted(source_dir.rglob("initial_*.gbw")):
            gbw_path = gbw_path.resolve()
            dest_path = run_dir / gbw_path.name
            if gbw_path == dest_path.resolve():
                continue
            if dest_path.exists():
                gbw_path.unlink()
                continue
            shutil.move(str(gbw_path), str(dest_path))
            moved += 1
    return moved


def _read_atoms_list(extxyz_path: Path) -> list[Atoms]:
    atoms_data = read(str(extxyz_path), index=":")
    if isinstance(atoms_data, Atoms):
        return [atoms_data]
    return list(atoms_data)


def _parse_success_fraction(value, key: str) -> float:
    try:
        fraction = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number between 0 and 1.") from exc
    if fraction <= 0.0 or fraction > 1.0:
        raise ValueError(f"{key} must be > 0 and <= 1.")
    return fraction


def _unique_labels(atoms_list: list[Atoms]) -> list[str]:
    labels = [str(atoms.info.get("label", "") or "").strip() for atoms in atoms_list]
    if any(not label for label in labels):
        return []
    if len(set(labels)) != len(labels):
        return []
    return labels


def _qm_output_completion(qm_input_extxyz: Path, qm_output_extxyz: Path) -> dict:
    input_atoms = _read_atoms_list(qm_input_extxyz)
    output_atoms = _read_atoms_list(qm_output_extxyz)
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


def initial_gbw_seed_warning(qm_input_path: Path) -> str:
    atoms_list = _read_atoms_list(qm_input_path)
    if len(atoms_list) <= 1:
        return ""
    if any("label" not in atoms.info for atoms in atoms_list):
        return (
            "Skipping initial_*.gbw seeding because QM input has multiple structures "
            "and at least one structure has no label."
        )
    if any(bool(atoms.info.get("openmlp_missing_source_label", False)) for atoms in atoms_list):
        return (
            "Skipping initial_*.gbw seeding because this multi-structure input was "
            "derived from molecules without header labels."
        )
    return ""


@guarded_qm
def qm_calculation_node(state: PipelineState) -> PipelineState:
    qm_input_extxyz = state.get("qm_input_extxyz") or state.get("output_structures")
    if not qm_input_extxyz:
        raise ValueError("qm_input_extxyz is required or provide output_structures from step 1.")

    qm_input_path = Path(qm_input_extxyz).resolve()
    if not qm_input_path.exists():
        raise FileNotFoundError(f"QM input extxyz not found: {qm_input_path}")

    calc_type = state.get("qm_calc_type", "engrad")
    calculator_type = state.get("qm_calculator_type", "orca")
    qm_simple_input = str(state.get("qm_simple_input", "") or "")
    n_core = int(state.get("qm_n_core", 24))
    qm_nprocs = int(state.get("qm_nprocs", n_core) or n_core)
    qm_maxcore = int(state.get("qm_maxcore", 2200) or 2200)
    qm_workers_per_job = int(state.get("qm_workers_per_job", 0) or 0)
    qm_validation_config = state.get("qm_validation_config", {}) or {}
    qm_scratch_config = state.get("qm_scratch_config", {}) or {}
    qm_outputs_config = state.get("qm_outputs_config", {}) or {}
    calculate_charges = bool(state.get("qm_calculate_charges", True))
    min_success_fraction = _parse_success_fraction(
        state.get("qm_min_success_fraction", 1.0),
        "qm_min_success_fraction",
    )
    enforce_min_success_fraction = bool(state.get("qm_enforce_min_success_fraction", True))
    qm_executable_path = state.get("qm_executable_path")
    if calculator_type.lower() == "orca" and not qm_executable_path:
        raise ValueError("qm_executable_path is required when qm_calculator_type is 'orca'.")
    if calculator_type.lower() != "orca":
        qm_executable_path = qm_executable_path or "unused"

    workdir = Path(state.get("qm_workdir", str(qm_input_path.parent))).resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    runner_script = Path(__file__).resolve().parent / "qm_calc" / "runCalculateGeomWithQM.py"
    if not runner_script.exists():
        raise FileNotFoundError(f"QM runner script not found: {runner_script}")

    staged_input_path = workdir / qm_input_path.name
    if qm_input_path.resolve() != staged_input_path.resolve():
        shutil.copy2(str(qm_input_path), str(staged_input_path))
    source_dirs = state.get("qm_initial_gbw_source_dirs", [])
    gbw_warning = initial_gbw_seed_warning(staged_input_path)
    moved_gbw = 0
    if gbw_warning:
        print(f"WARNING: {gbw_warning}")
    else:
        moved_gbw = seed_initial_gbw_files(
            qm_input_name=staged_input_path.name,
            calc_type=calc_type,
            qm_workdir=workdir,
            source_dirs=source_dirs if isinstance(source_dirs, list) else [],
        )

    qm_python = str(state.get("qm_python_path", "python"))
    command = [
        qm_python,
        str(runner_script),
        "-in_extxyz",
        str(staged_input_path),
        "-qm_executable_path",
        str(qm_executable_path),
        "-calc_type",
        calc_type,
        "-calculator_type",
        calculator_type,
        "-n_core",
        str(n_core),
        "-qm_nprocs",
        str(qm_nprocs),
        "-qm_maxcore",
        str(qm_maxcore),
        "-qm_workers_per_job",
        str(qm_workers_per_job),
        "-qm_validation_json",
        json.dumps(qm_validation_config),
        "-qm_scratch_json",
        json.dumps(qm_scratch_config),
        "-qm_outputs_json",
        json.dumps(qm_outputs_config),
        "-calculate_charges",
        "1" if calculate_charges else "0",
    ]
    if qm_simple_input.strip():
        command.extend(["-qm_simple_input", qm_simple_input])
    if bool(state.get("qm_keep_out_dir", False)):
        command.append("--keep-out-dir")

    resume = prepare_qm_resume(workdir, staged_input_path,
                               workdir / f"{calc_type}_{staged_input_path.name}")
    if resume["missing_labels"]:
        completed = subprocess.run(
            command,
            cwd=str(workdir),
            capture_output=True,
            text=True,
            check=False,
        )

        if completed.returncode != 0:
            raise RuntimeError(
                "QM calculation step failed.\n"
                f"Command: {' '.join(command)}\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )

    input_name = staged_input_path.name
    qm_output_extxyz = workdir / f"{calc_type}_{input_name}"
    qm_output_csv = workdir / f"{calc_type}_{input_name.replace('.extxyz', '.csv')}"

    if not qm_output_extxyz.exists():
        # Fallback: find candidate extxyz files produced in qm_workdir.
        candidates = sorted(
            workdir.glob(f"{calc_type}_*.extxyz"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            qm_output_extxyz = candidates[0]
            qm_output_csv = qm_output_extxyz.with_suffix(".csv")
        else:
            raise FileNotFoundError(
                "QM run finished but no QM-labeled extxyz was produced. "
                f"Expected: {workdir / f'{calc_type}_{input_name}'}; "
                f"workdir={workdir}. This usually means all QM frames failed/convergence issues."
            )
    completion = _qm_output_completion(staged_input_path, qm_output_extxyz)
    success_fraction = float(completion["success_fraction"])
    if enforce_min_success_fraction and success_fraction < min_success_fraction:
        raise RuntimeError(
            "QM finished but too few structures were successfully written: "
            f"{completion['completed_count']}/{completion['input_count']} structures are available "
            f"({success_fraction:.3f}); required qm_min_success_fraction={min_success_fraction:.3f}. "
            f"output={qm_output_extxyz}"
        )
    use_cohesive_energy = bool(state.get("qm_use_cohesive_energy", False))
    if use_cohesive_energy:
        atomic_self_energy_workdir = Path(
            state.get("qm_atomic_self_energy_workdir", str(workdir))
        ).resolve()
        symbols_selfenergy_pair = ensure_atomic_self_energies(
            qm_output_extxyz=qm_output_extxyz,
            workdir=atomic_self_energy_workdir,
            qm_executable_path=str(qm_executable_path),
            calc_type=calc_type,
            n_core=n_core,
            qm_simple_input=qm_simple_input,
            qm_nprocs=qm_nprocs,
            qm_maxcore=qm_maxcore,
            existing_self_energies=state.get("qm_symbols_selfenergy_pair") or {},
        )
        qm_output_extxyz = apply_cohesive_energy(
            qm_output_extxyz=qm_output_extxyz,
            workdir=workdir,
            symbols_selfenergy_pair=symbols_selfenergy_pair,
            qm_python_path=qm_python,
        )

    return {
        "qm_output_extxyz": str(qm_output_extxyz),
        "qm_output_csv": str(qm_output_csv),
        "notes": (
            f"QM calculation finished for {input_name} in {workdir}. "
            f"Structures={completion['completed_count']}/{completion['input_count']} "
            f"({success_fraction:.3f}); moved initial_gbw={moved_gbw}."
        ),
    }
