"""Method-aware validation for QM energies and gradients."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from ase.units import Bohr, Hartree


_FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"


DEFAULT_VALIDATION: Dict[str, Any] = {
    "enabled": False,
    "required_properties": "auto",
    "warning_action": "quarantine",
    "hard_checks": {
        "normal_termination": True,
        "electronic_convergence": True,
        "method_completion": True,
        "fresh_output_files": True,
        "finite_energy": True,
        "finite_forces": True,
        "correct_force_shape": True,
        "gradient_file_complete": True,
        "energy_consistency": {"enabled": True, "tolerance_ev": 1.0e-5},
        "force_consistency": {"enabled": True, "tolerance_ev_per_angstrom": 1.0e-5},
    },
    "warnings": {
        "min_homo_lumo_gap_ev": None,
        "max_net_force_ev_per_angstrom": 0.0,
        "max_abs_force_ev_per_angstrom": 0.0,
    },
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def normalize_validation_config(config: Optional[Dict[str, Any]], calc_type: str) -> Dict[str, Any]:
    result = deep_merge(DEFAULT_VALIDATION, config or {})
    required = result.get("required_properties", "auto")
    if required == "auto" or required is None:
        required = ["energy", "forces"] if str(calc_type).lower() in {"engrad", "gradient", "forces"} else ["energy"]
    if isinstance(required, str):
        required = [item.strip().lower() for item in required.split(",") if item.strip()]
    result["required_properties"] = list(required)
    if result.get("warning_action") not in {"accept", "quarantine", "reject"}:
        raise ValueError("validation.warning_action must be accept, quarantine, or reject")
    return result


@dataclass
class ValidationResult:
    status: str
    reasons: str
    backend: str
    method_family: str
    required_properties: str
    energy_ev: Optional[float] = None
    force_rms_ev_per_angstrom: Optional[float] = None
    force_max_abs_ev_per_angstrom: Optional[float] = None
    net_force_norm_ev_per_angstrom: Optional[float] = None
    homo_lumo_gap_ev: Optional[float] = None
    electronic_iterations: Optional[int] = None
    wall_minutes: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _last_float(pattern: str, text: str) -> Optional[float]:
    values = re.findall(pattern, text, re.I)
    if not values:
        return None
    value = values[-1]
    if isinstance(value, tuple):
        value = value[-1]
    return float(str(value).replace("D", "E").replace("d", "e"))


def detect_method_family(simple_input: str) -> str:
    value = simple_input.upper()
    if "CCSD" in value:
        return "coupled_cluster"
    if "MP2" in value:
        return "mp2"
    return "scf"


def _parse_engrad(path: Path, natoms: int) -> Tuple[float, np.ndarray]:
    values: List[float] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            values.append(float(line.replace("D", "E").replace("d", "e")))
        except ValueError:
            continue
    if len(values) < 2 or int(round(values[0])) != natoms:
        raise ValueError("gradient-file atom count is missing or inconsistent")
    required = 2 + 3 * natoms
    if len(values) < required:
        raise ValueError(f"gradient file has {max(0, len(values)-2)} of {3*natoms} values")
    energy = values[1]
    gradient = np.asarray(values[2:required], dtype=float).reshape(natoms, 3)
    if not math.isfinite(energy) or not np.isfinite(gradient).all():
        raise ValueError("gradient-file energy or gradients contain NaN/Inf")
    return energy, -gradient * Hartree / Bohr


def _gap_ev(text: str) -> Optional[float]:
    sections = text.split("ORBITAL ENERGIES")
    if len(sections) < 2:
        return None
    occupied: List[float] = []
    virtual: List[float] = []
    for line in sections[-1].splitlines():
        match = re.match(rf"^\s*\d+\s+({_FLOAT})\s+({_FLOAT})\s+({_FLOAT})\s*$", line)
        if not match:
            if occupied and virtual:
                break
            continue
        target = occupied if float(match.group(1)) > 1.0e-6 else virtual
        target.append(float(match.group(3).replace("D", "E")))
    return min(virtual) - max(occupied) if occupied and virtual else None


def validate_orca_result(
    atoms,
    *,
    calc_type: str,
    simple_input: str,
    config: Dict[str, Any],
    label: str = "orca",
    attempt_started_at: Optional[float] = None,
) -> ValidationResult:
    config = normalize_validation_config(config, calc_type)
    required = config["required_properties"]
    checks = config["hard_checks"]
    warnings = config["warnings"]
    output_path = Path(f"{label}.out")
    engrad_path = Path(f"{label}.engrad")
    hard: List[str] = []
    soft: List[str] = []
    text = output_path.read_text(encoding="utf-8", errors="replace") if output_path.exists() else ""
    upper = text.upper()
    family = detect_method_family(simple_input)

    if checks.get("normal_termination", True) and "ORCA TERMINATED NORMALLY" not in upper:
        hard.append("normal-termination marker absent")
    if any(marker in upper for marker in ("ORCA FINISHED BY ERROR TERMINATION", "SCF NOT CONVERGED", "THE SCF DID NOT CONVERGE", "WAVEFUNCTION NOT FULLY CONVERGED")):
        hard.append("ORCA error or unconverged-wavefunction marker present")
    if checks.get("fresh_output_files", True) and attempt_started_at is not None:
        for path in [output_path] + ([engrad_path] if "forces" in required else []):
            if not path.exists() or path.stat().st_mtime + 1.0 < attempt_started_at:
                hard.append(f"missing or stale {path.name}")

    scf_matches = re.findall(r"SCF CONVERGED AFTER\s+(\d+)\s+CYCLES", upper)
    iterations = int(scf_matches[-1]) if scf_matches else None
    if checks.get("electronic_convergence", True) and iterations is None:
        hard.append("explicit electronic-convergence marker absent")
    if checks.get("method_completion", True):
        if family == "mp2" and not re.search(r"(?:RI-)?MP2 CORRELATION ENERGY|E\(MP2\)", upper):
            hard.append("MP2 completion marker absent")
        elif family == "coupled_cluster" and not re.search(r"E\([^\n]*CCSD|CCSD[^\n]*(?:ENERGY|CONVERGED)", upper):
            hard.append("coupled-cluster completion marker absent")
        elif family == "scf" and "FINAL SINGLE POINT ENERGY" not in upper:
            hard.append("SCF/DFT final-energy marker absent")
        if "forces" in required and "THE FINAL MP2 GRADIENT" not in upper and family == "mp2":
            hard.append("MP2-gradient completion marker absent")

    energy = atoms.get_potential_energy()
    if checks.get("finite_energy", True) and not math.isfinite(float(energy)):
        hard.append("energy contains NaN/Inf")
    output_energy_h = _last_float(rf"FINAL SINGLE POINT ENERGY\s+({_FLOAT})", text)
    if output_energy_h is None:
        hard.append("final energy could not be parsed")

    forces = None
    engrad_energy_h = None
    engrad_forces = None
    if "forces" in required:
        try:
            forces = np.asarray(atoms.get_forces(), dtype=float)
        except Exception as exc:
            hard.append(f"forces could not be read: {exc}")
        if forces is not None:
            if checks.get("correct_force_shape", True) and forces.shape != (len(atoms), 3):
                hard.append(f"force shape {forces.shape} != {(len(atoms), 3)}")
            if checks.get("finite_forces", True) and not np.isfinite(forces).all():
                hard.append("forces contain NaN/Inf")
        if checks.get("gradient_file_complete", True) or checks.get("energy_consistency", {}).get("enabled", True) or checks.get("force_consistency", {}).get("enabled", True):
            try:
                engrad_energy_h, engrad_forces = _parse_engrad(engrad_path, len(atoms))
            except Exception as exc:
                hard.append(str(exc))

    energy_check = checks.get("energy_consistency", {})
    if energy_check.get("enabled", True) and output_energy_h is not None:
        tolerance = float(energy_check.get("tolerance_ev", 1.0e-5))
        references = [("ASE/output", abs(float(energy) - output_energy_h * Hartree))]
        if engrad_energy_h is not None:
            references.append(("output/gradient-file", abs(output_energy_h - engrad_energy_h) * Hartree))
        for name, difference in references:
            if difference > tolerance:
                hard.append(f"{name} energy mismatch {difference:.3e} eV > {tolerance:.3e} eV")

    force_check = checks.get("force_consistency", {})
    if force_check.get("enabled", True) and forces is not None and engrad_forces is not None and forces.shape == engrad_forces.shape:
        difference = float(np.max(np.abs(forces - engrad_forces)))
        tolerance = float(force_check.get("tolerance_ev_per_angstrom", 1.0e-5))
        if difference > tolerance:
            hard.append(f"ASE/gradient-file force mismatch {difference:.3e} eV/Angstrom > {tolerance:.3e}")

    force_rms = force_max = net_force = None
    if forces is not None and forces.shape == (len(atoms), 3) and np.isfinite(forces).all():
        force_rms = float(np.sqrt(np.mean(forces ** 2)))
        force_max = float(np.max(np.abs(forces)))
        net_force = float(np.linalg.norm(np.sum(forces, axis=0)))
    gap = _gap_ev(text)
    # A minimum gap of zero is meaningful; only null/omission disables it.
    gap_limit = warnings.get("min_homo_lumo_gap_ev")
    if gap_limit is not None and gap is not None:
        gap_limit = float(gap_limit)
        if gap < gap_limit:
            soft.append(f"small HOMO-LUMO gap {gap:.6g} crosses threshold {gap_limit:.6g}")
    limits = (
        ("net force", net_force, warnings.get("max_net_force_ev_per_angstrom", 0), lambda x, y: x > y),
        ("maximum force", force_max, warnings.get("max_abs_force_ev_per_angstrom", 0), lambda x, y: x > y),
    )
    for name, value, limit, compare in limits:
        limit = float(limit or 0)
        if limit > 0 and value is not None and compare(value, limit):
            soft.append(f"{name} {value:.6g} crosses threshold {limit:.6g}")

    wall_minutes = None
    matches = re.findall(r"TOTAL RUN TIME:\s*(\d+)\s+days\s+(\d+)\s+hours\s+(\d+)\s+minutes\s+(\d+)\s+seconds\s+(\d+)\s+msec", text, re.I)
    if matches:
        days, hours, minutes, seconds, msec = map(int, matches[-1])
        wall_minutes = days * 1440 + hours * 60 + minutes + seconds / 60 + msec / 60000

    warning_action = config.get("warning_action", "quarantine")
    if hard:
        status = "rejected"
    elif soft and warning_action == "quarantine":
        status = "quarantined"
    elif soft and warning_action == "reject":
        status = "rejected"
    else:
        status = "accepted"
    reasons = "; ".join(hard if hard else soft)
    return ValidationResult(
        status=status, reasons=reasons, backend="orca", method_family=family,
        required_properties=",".join(required), energy_ev=float(energy),
        force_rms_ev_per_angstrom=force_rms, force_max_abs_ev_per_angstrom=force_max,
        net_force_norm_ev_per_angstrom=net_force, homo_lumo_gap_ev=gap,
        electronic_iterations=iterations, wall_minutes=wall_minutes,
    )
