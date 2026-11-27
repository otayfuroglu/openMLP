from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write


LOW_ENERGY_KEY = "low_energy"
LOW_FORCES_KEY = "low_forces"
HIGH_ENERGY_KEY = "high_energy"
HIGH_FORCES_KEY = "high_forces"
DELTA_ENERGY_KEY = "delta_energy"
DELTA_FORCES_KEY = "delta_forces"


def _read_atoms_list(extxyz_path: Path) -> List[Atoms]:
    atoms_data = read(str(extxyz_path), index=":")
    if isinstance(atoms_data, Atoms):
        return [atoms_data]
    return list(atoms_data)


def _get_energy(atoms: Atoms, key: str = "energy") -> float:
    if key in atoms.info:
        return float(atoms.info[key])
    if key == "energy":
        try:
            return float(atoms.get_potential_energy())
        except Exception as exc:
            raise KeyError("Could not read energy from Atoms.info or calculator.") from exc
    raise KeyError(f"Missing energy key: {key}")


def _get_forces(atoms: Atoms, key: str = "forces") -> np.ndarray:
    if key in atoms.arrays:
        return np.asarray(atoms.arrays[key], dtype=float).copy()
    if key == "forces":
        try:
            return np.asarray(atoms.get_forces(), dtype=float).copy()
        except Exception as exc:
            raise KeyError("Could not read forces from Atoms.arrays or calculator.") from exc
    raise KeyError(f"Missing forces key: {key}")


def _ensure_label(atoms: Atoms, label: str) -> bool:
    if str(atoms.info.get("label", "") or "").strip():
        return False
    atoms.info["label"] = label
    return True


def _set_training_calculator(atoms: Atoms, energy: float, forces: np.ndarray) -> None:
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=float(energy),
        forces=np.asarray(forces, dtype=float),
    )


def _copy_atoms_with_calculator(atoms: Atoms) -> Atoms:
    copied = atoms.copy()
    try:
        energy = _get_energy(atoms, "energy")
        forces = _get_forces(atoms, "forces")
    except Exception:
        return copied
    _set_training_calculator(copied, energy=energy, forces=forces)
    return copied


def _resolve_selection_count(total_count: int, n_structures: int | float | str | None) -> int | None:
    if n_structures in (None, ""):
        return None
    try:
        value = float(str(n_structures).strip())
    except ValueError as exc:
        raise ValueError("delta data_selection.n_structures must be a count or a fraction.") from exc
    if value <= 0:
        raise ValueError("delta data_selection.n_structures must be > 0.")
    if value < 1:
        return max(1, min(total_count, int(np.ceil(total_count * value))))
    if not value.is_integer():
        raise ValueError(
            "delta data_selection.n_structures values > 1 must be integer counts; "
            "use a value between 0 and 1 for proportions."
        )
    return min(total_count, int(value))


def prepare_low_level_delta_dataset(
    input_extxyz: Path,
    output_extxyz: Path,
    overwrite: bool = False,
) -> Dict:
    """Make a low-level labeled extxyz explicit for delta learning.

    If structures already contain low_energy and low_forces, they are kept.
    Otherwise, ordinary energy/forces are copied into low_energy/low_forces.
    The original energy/forces are preserved so the file can still be used as a
    normal NequIP dataset.
    """

    input_extxyz = Path(input_extxyz).resolve()
    output_extxyz = Path(output_extxyz).resolve()
    atoms_list = _read_atoms_list(input_extxyz)
    if not atoms_list:
        raise ValueError(f"No structures found in {input_extxyz}")

    copied_count = 0
    already_ready_count = 0
    generated_label_count = 0
    prepared: List[Atoms] = []

    for idx, atoms in enumerate(atoms_list):
        prepared_atoms = _copy_atoms_with_calculator(atoms)
        generated_label_count += int(
            _ensure_label(prepared_atoms, f"{input_extxyz.stem}_m{idx:06d}")
        )

        has_low_energy = LOW_ENERGY_KEY in prepared_atoms.info
        has_low_forces = LOW_FORCES_KEY in prepared_atoms.arrays
        if has_low_energy and has_low_forces and not overwrite:
            already_ready_count += 1
            prepared.append(prepared_atoms)
            continue

        low_energy = _get_energy(atoms, "energy")
        low_forces = _get_forces(atoms, "forces")
        if low_forces.shape != (len(prepared_atoms), 3):
            raise ValueError(
                f"Forces shape mismatch for label={prepared_atoms.info.get('label')}: "
                f"expected {(len(prepared_atoms), 3)}, got {low_forces.shape}"
            )

        prepared_atoms.info[LOW_ENERGY_KEY] = float(low_energy)
        prepared_atoms.arrays[LOW_FORCES_KEY] = low_forces
        copied_count += 1
        prepared.append(prepared_atoms)

    output_extxyz.parent.mkdir(parents=True, exist_ok=True)
    if output_extxyz.exists():
        output_extxyz.unlink()
    write(str(output_extxyz), prepared, format="extxyz")

    return {
        "delta_ready_low_level_extxyz": str(output_extxyz),
        "structure_count": len(prepared),
        "already_delta_ready_count": already_ready_count,
        "copied_energy_forces_count": copied_count,
        "generated_label_count": generated_label_count,
    }


def select_delta_structures(
    input_extxyz: Path,
    output_extxyz: Path,
    method: str = "all",
    n_structures: int | float | str | None = None,
    stride: int = 1,
    seed: int = 123,
    label_list_path: Path | None = None,
) -> Dict:
    """Select low-level structures that should receive high-level QM labels."""

    input_extxyz = Path(input_extxyz).resolve()
    output_extxyz = Path(output_extxyz).resolve()
    atoms_list = _read_atoms_list(input_extxyz)
    if not atoms_list:
        raise ValueError(f"No structures found in {input_extxyz}")

    method = str(method or "all").strip().lower()
    resolved_n_structures = _resolve_selection_count(len(atoms_list), n_structures)
    indices: Sequence[int]
    if method == "all":
        indices = list(range(len(atoms_list)))
    elif method == "stride":
        stride = int(stride)
        if stride < 1:
            raise ValueError("delta selection stride must be >= 1.")
        indices = list(range(0, len(atoms_list), stride))
        if resolved_n_structures is not None:
            indices = list(indices)[:resolved_n_structures]
    elif method == "random":
        n_select = len(atoms_list) if resolved_n_structures is None else resolved_n_structures
        n_select = min(n_select, len(atoms_list))
        rng = np.random.default_rng(int(seed))
        indices = sorted(int(i) for i in rng.choice(len(atoms_list), size=n_select, replace=False))
    elif method == "label_list":
        if label_list_path is None:
            raise ValueError("label_list_path is required for delta selection method=label_list.")
        labels = [
            line.strip()
            for line in Path(label_list_path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        requested_labels = list(dict.fromkeys(labels))
        first_index_by_label: Dict[str, int] = {}
        for idx, atoms in enumerate(atoms_list):
            label = str(atoms.info.get("label", "") or "").strip()
            if label and label not in first_index_by_label:
                first_index_by_label[label] = idx
        missing = sorted(label for label in requested_labels if label not in first_index_by_label)
        if missing:
            raise ValueError(
                "Delta selection label_list contains labels not found in dataset: "
                + ", ".join(missing[:20])
            )
        indices = [first_index_by_label[label] for label in requested_labels]
    else:
        raise ValueError(
            "Unsupported delta selection method. Expected one of: all, random, stride, label_list."
        )

    selected = [atoms_list[idx] for idx in indices]
    if not selected:
        raise ValueError("Delta selection produced zero structures.")

    output_extxyz.parent.mkdir(parents=True, exist_ok=True)
    if output_extxyz.exists():
        output_extxyz.unlink()
    write(str(output_extxyz), selected, format="extxyz")
    return {
        "selected_low_level_extxyz": str(output_extxyz),
        "input_extxyz": str(input_extxyz),
        "method": method,
        "input_count": len(atoms_list),
        "selected_count": len(selected),
        "n_structures": n_structures,
        "resolved_n_structures": resolved_n_structures,
        "indices": list(indices),
    }


def _label_map(atoms_list: Iterable[Atoms]) -> Tuple[Dict[str, Atoms], bool]:
    mapping: Dict[str, Atoms] = {}
    all_unique = True
    for atoms in atoms_list:
        label = str(atoms.info.get("label", "") or "").strip()
        if not label or label in mapping:
            all_unique = False
            continue
        mapping[label] = atoms
    return mapping, all_unique


def _pair_low_high_structures(
    low_atoms: List[Atoms],
    high_atoms: List[Atoms],
    strict_label_match: bool = False,
) -> Tuple[List[Tuple[Atoms, Atoms]], str]:
    low_by_label, low_unique = _label_map(low_atoms)
    high_by_label, high_unique = _label_map(high_atoms)
    if low_unique and high_unique and len(low_by_label) == len(low_atoms) and len(high_by_label) == len(high_atoms):
        missing_in_high = sorted(set(low_by_label) - set(high_by_label))
        if missing_in_high:
            raise ValueError(
                "High-level dataset is missing labels selected from the low-level dataset: "
                + ", ".join(missing_in_high[:20])
            )
        match_mode = "label" if len(low_by_label) == len(high_by_label) else "label_high_superset"
        return [(low_by_label[label], high_by_label[label]) for label in sorted(low_by_label)], match_mode

    if strict_label_match:
        raise ValueError(
            "Strict label matching requested, but one or both datasets have missing or duplicate labels."
        )
    if len(low_atoms) != len(high_atoms):
        raise ValueError(
            "Cannot fall back to index matching because low/high datasets have different sizes: "
            f"{len(low_atoms)} != {len(high_atoms)}"
        )
    return list(zip(low_atoms, high_atoms)), "index"


def build_delta_dataset(
    low_level_extxyz: Path,
    high_level_extxyz: Path,
    output_extxyz: Path,
    strict_label_match: bool = False,
    max_delta_force_abs: float = 0.0,
    filter_report_csv: Path | None = None,
) -> Dict:
    """Combine low/high labeled structures and write delta labels."""

    low_atoms = _read_atoms_list(Path(low_level_extxyz).resolve())
    high_atoms = _read_atoms_list(Path(high_level_extxyz).resolve())
    pairs, match_mode = _pair_low_high_structures(
        low_atoms=low_atoms,
        high_atoms=high_atoms,
        strict_label_match=strict_label_match,
    )

    max_delta_force_abs = float(max_delta_force_abs or 0.0)
    if max_delta_force_abs < 0.0:
        raise ValueError("Delta-force filter threshold must be >= 0.")

    delta_atoms_list: List[Atoms] = []
    rejected_rows: List[Dict[str, str | float]] = []
    for low, high in pairs:
        if len(low) != len(high) or low.get_chemical_symbols() != high.get_chemical_symbols():
            raise ValueError(
                "Low/high structure mismatch for label="
                f"{low.info.get('label', '<missing>')}: atom count or symbols differ."
            )

        low_energy = _get_energy(low, LOW_ENERGY_KEY)
        low_forces = _get_forces(low, LOW_FORCES_KEY)
        high_energy = (
            _get_energy(high, HIGH_ENERGY_KEY)
            if HIGH_ENERGY_KEY in high.info
            else _get_energy(high, "energy")
        )
        high_forces = (
            _get_forces(high, HIGH_FORCES_KEY)
            if HIGH_FORCES_KEY in high.arrays
            else _get_forces(high, "forces")
        )

        delta_forces = high_forces - low_forces
        delta_energy = float(high_energy - low_energy)
        high_force_max_abs = float(np.max(np.abs(high_forces))) if high_forces.size else 0.0
        low_force_max_abs = float(np.max(np.abs(low_forces))) if low_forces.size else 0.0
        delta_force_max_abs = float(np.max(np.abs(delta_forces))) if delta_forces.size else 0.0

        reject_reasons = []
        if max_delta_force_abs > 0.0 and delta_force_max_abs > max_delta_force_abs:
            reject_reasons.append(f"delta_force_max_abs>{max_delta_force_abs:g}")
        if reject_reasons:
            rejected_rows.append(
                {
                    "label": str(low.info.get("label", high.info.get("label", ""))),
                    "reason": ";".join(reject_reasons),
                    "low_force_max_abs": low_force_max_abs,
                    "high_force_max_abs": high_force_max_abs,
                    "delta_force_max_abs": delta_force_max_abs,
                    "low_energy": float(low_energy),
                    "high_energy": float(high_energy),
                    "delta_energy": delta_energy,
                }
            )
            continue

        out_atoms = _copy_atoms_with_calculator(low)
        out_atoms.info[LOW_ENERGY_KEY] = float(low_energy)
        out_atoms.arrays[LOW_FORCES_KEY] = np.asarray(low_forces, dtype=float)
        out_atoms.info[HIGH_ENERGY_KEY] = float(high_energy)
        out_atoms.arrays[HIGH_FORCES_KEY] = np.asarray(high_forces, dtype=float)
        out_atoms.info[DELTA_ENERGY_KEY] = delta_energy
        out_atoms.arrays[DELTA_FORCES_KEY] = np.asarray(delta_forces, dtype=float)

        # Make ordinary NequIP training use the delta target by default.
        _set_training_calculator(out_atoms, energy=delta_energy, forces=delta_forces)
        delta_atoms_list.append(out_atoms)

    if not delta_atoms_list:
        raise ValueError(
            "Delta force filtering rejected all structures. Increase thresholds or inspect high-level QM."
        )

    output_extxyz = Path(output_extxyz).resolve()
    output_extxyz.parent.mkdir(parents=True, exist_ok=True)
    if output_extxyz.exists():
        output_extxyz.unlink()
    write(str(output_extxyz), delta_atoms_list, format="extxyz")

    report_path = ""
    if filter_report_csv is not None and (
        rejected_rows or max_delta_force_abs > 0.0
    ):
        filter_report_csv = Path(filter_report_csv).resolve()
        filter_report_csv.parent.mkdir(parents=True, exist_ok=True)
        with filter_report_csv.open("w", encoding="utf-8", newline="") as handle:
            fieldnames = [
                "label",
                "reason",
                "low_force_max_abs",
                "high_force_max_abs",
                "delta_force_max_abs",
                "low_energy",
                "high_energy",
                "delta_energy",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rejected_rows)
        report_path = str(filter_report_csv)

    return {
        "delta_extxyz": str(output_extxyz),
        "structure_count": len(delta_atoms_list),
        "input_pair_count": len(pairs),
        "rejected_count": len(rejected_rows),
        "force_filter_report_csv": report_path,
        "max_delta_force_abs": max_delta_force_abs,
        "match_mode": match_mode,
        "energy_key": DELTA_ENERGY_KEY,
        "forces_key": DELTA_FORCES_KEY,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare/build delta-learning extxyz datasets."
    )
    parser.add_argument(
        "--low-level-extxyz",
        default="",
        help=(
            "Low-level labeled extxyz. If omitted, --run-root must point to a "
            "completed OpenMLP run containing cycle_report.json."
        ),
    )
    parser.add_argument(
        "--run-root",
        default="",
        help="Completed OpenMLP run root. Used to read final_dataset when --low-level-extxyz is omitted.",
    )
    parser.add_argument(
        "--output-low-level-extxyz",
        default="",
        help="Prepared delta-ready low-level extxyz. Default: delta_ready_<input name>.",
    )
    parser.add_argument(
        "--overwrite-low-labels",
        action="store_true",
        help="Recompute low_energy/low_forces from energy/forces even if low labels exist.",
    )
    parser.add_argument(
        "--high-level-extxyz",
        default="",
        help="Optional high-level labeled extxyz. If provided, delta labels are written too.",
    )
    parser.add_argument(
        "--delta-output-extxyz",
        default="",
        help="Output extxyz with low/high/delta labels. Default: delta_<low input name>.",
    )
    parser.add_argument(
        "--strict-label-match",
        action="store_true",
        help="Require low/high structures to match by unique labels; do not fall back to index order.",
    )
    parser.add_argument(
        "--max-delta-force-abs",
        type=float,
        default=0.0,
        help="Reject delta frames with max(abs(high_forces - low_forces)) above this value. 0 disables.",
    )
    return parser.parse_args()


def _low_level_from_run_root(run_root: Path) -> Path:
    report_path = Path(run_root).resolve() / "cycle_report.json"
    if not report_path.exists():
        raise FileNotFoundError(
            f"Could not find cycle_report.json in run root: {report_path}"
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    final_dataset = str(report.get("final_dataset", "") or "").strip()
    if not final_dataset:
        raise ValueError(f"cycle_report.json does not contain final_dataset: {report_path}")
    final_dataset_path = Path(final_dataset).resolve()
    if not final_dataset_path.exists():
        raise FileNotFoundError(
            f"final_dataset from cycle_report.json does not exist: {final_dataset_path}"
        )
    return final_dataset_path


def main() -> None:
    args = _parse_args()
    if args.low_level_extxyz.strip():
        low_input = Path(args.low_level_extxyz).resolve()
    elif args.run_root.strip():
        low_input = _low_level_from_run_root(Path(args.run_root).resolve())
    else:
        raise ValueError("Provide --low-level-extxyz or --run-root.")

    prepared_low = (
        Path(args.output_low_level_extxyz).resolve()
        if args.output_low_level_extxyz.strip()
        else (
            Path(args.run_root).resolve() / "delta" / f"delta_ready_{low_input.name}"
            if args.run_root.strip()
            else low_input.with_name(f"delta_ready_{low_input.name}")
        )
    )
    report = {
        "low_level_source_extxyz": str(low_input),
        "prepare_low_level": prepare_low_level_delta_dataset(
            input_extxyz=low_input,
            output_extxyz=prepared_low,
            overwrite=bool(args.overwrite_low_labels),
        )
    }
    if args.high_level_extxyz.strip():
        delta_output = (
            Path(args.delta_output_extxyz).resolve()
            if args.delta_output_extxyz.strip()
            else low_input.with_name(f"delta_{low_input.name}")
        )
        report["build_delta"] = build_delta_dataset(
            low_level_extxyz=prepared_low,
            high_level_extxyz=Path(args.high_level_extxyz).resolve(),
            output_extxyz=delta_output,
            strict_label_match=bool(args.strict_label_match),
            max_delta_force_abs=float(args.max_delta_force_abs),
            filter_report_csv=delta_output.with_name(f"{delta_output.stem}_force_filter_report.csv"),
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
