from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ase import Atoms
from ase.calculators.orca import ORCA, OrcaProfile
from ase.io import read


DEFAULT_QM_SIMPLE_INPUT = (
    "{calc_type} PBE D4 DEF2-TZVP DEF2/J RIJDX MINIPRINT "
    "NOPRINTMOS NoKeepInts NOKEEPDENS CHELPG AIM"
)

# Neutral gas-phase atomic spin multiplicities for common elements.
# Unknown elements fall back to singlet, but the choice is recorded in JSON.
NEUTRAL_ATOM_MULTIPLICITIES = {
    "H": 2,
    "He": 1,
    "Li": 2,
    "Be": 1,
    "B": 2,
    "C": 3,
    "N": 4,
    "O": 3,
    "F": 2,
    "Ne": 1,
    "Na": 2,
    "Mg": 1,
    "Al": 2,
    "Si": 3,
    "P": 4,
    "S": 3,
    "Cl": 2,
    "Ar": 1,
    "K": 2,
    "Ca": 1,
    "Sc": 2,
    "Ti": 3,
    "V": 4,
    "Cr": 7,
    "Mn": 6,
    "Fe": 5,
    "Co": 4,
    "Ni": 3,
    "Cu": 2,
    "Zn": 1,
}


def default_qm_simple_input(calc_type: str) -> str:
    return DEFAULT_QM_SIMPLE_INPUT.format(calc_type=str(calc_type).upper())


def detect_elements(extxyz_path: Path) -> List[str]:
    atoms_data = read(str(extxyz_path), index=":")
    atoms_list = [atoms_data] if isinstance(atoms_data, Atoms) else list(atoms_data)
    return sorted({symbol for atoms in atoms_list for symbol in atoms.get_chemical_symbols()})


def _validate_orca_output(out_path: Path) -> None:
    if not out_path.exists():
        raise FileNotFoundError(f"Missing ORCA output file: {out_path}")
    text = out_path.read_text(encoding="utf-8", errors="replace")
    if "ORCA TERMINATED NORMALLY" not in text:
        raise RuntimeError(f"ORCA did not terminate normally: {out_path}")
    if "ORCA finished by error termination" in text:
        raise RuntimeError(f"ORCA error termination detected: {out_path}")


def calculate_atomic_self_energy(
    symbol: str,
    workdir: Path,
    qm_executable_path: str,
    calc_type: str,
    n_core: int,
    qm_simple_input: str = "",
    qm_nprocs: Optional[int] = None,
    qm_maxcore: int = 2200,
) -> Tuple[float, int]:
    atom_dir = (workdir / symbol).resolve()
    atom_dir.mkdir(parents=True, exist_ok=True)
    old_cwd = Path.cwd()
    multiplicity = int(NEUTRAL_ATOM_MULTIPLICITIES.get(symbol, 1))
    simple_input = qm_simple_input.strip() or default_qm_simple_input(calc_type)
    pal_nprocs = int(qm_nprocs) if qm_nprocs is not None else int(n_core)
    if pal_nprocs < 1:
        raise ValueError("qm_nprocs must be >= 1")

    try:
        os.chdir(atom_dir)
        atoms = Atoms(symbol, positions=[[0.0, 0.0, 0.0]], pbc=False)
        atoms.calc = ORCA(
            profile=OrcaProfile(qm_executable_path),
            charge=0,
            mult=multiplicity,
            orcasimpleinput=simple_input,
            orcablocks=(
                "%scf Convergence tight \n maxiter 250 \n AutoTRAHIter 70 end \n"
                f"%maxcore {int(qm_maxcore)} \n"
                f"%pal nprocs {pal_nprocs} end"
            ),
        )
        energy = float(atoms.get_potential_energy())
        _validate_orca_output(atom_dir / "orca.out")
        return energy, multiplicity
    finally:
        os.chdir(old_cwd)


def calculate_atomic_self_energies(
    symbols: Iterable[str],
    workdir: Path,
    qm_executable_path: str,
    calc_type: str,
    n_core: int,
    qm_simple_input: str = "",
    qm_nprocs: Optional[int] = None,
    qm_maxcore: int = 2200,
    existing_self_energies: Dict[str, float] | None = None,
) -> Dict:
    workdir.mkdir(parents=True, exist_ok=True)
    self_energies = {
        str(symbol): float(value)
        for symbol, value in (existing_self_energies or {}).items()
    }
    multiplicities: Dict[str, int] = {}
    simple_input = qm_simple_input.strip() or default_qm_simple_input(calc_type)
    resolved_qm_nprocs = int(qm_nprocs) if qm_nprocs is not None else int(n_core)
    if resolved_qm_nprocs < 1:
        raise ValueError("qm_nprocs must be >= 1")

    for symbol in sorted(set(symbols)):
        if symbol in self_energies:
            multiplicities[symbol] = int(NEUTRAL_ATOM_MULTIPLICITIES.get(symbol, 1))
            continue
        energy, multiplicity = calculate_atomic_self_energy(
            symbol=symbol,
            workdir=workdir,
            qm_executable_path=qm_executable_path,
            calc_type=calc_type,
            n_core=n_core,
            qm_simple_input=simple_input,
            qm_nprocs=resolved_qm_nprocs,
            qm_maxcore=qm_maxcore,
        )
        self_energies[symbol] = energy
        multiplicities[symbol] = multiplicity

    return {
        "self_energies": self_energies,
        "multiplicities": multiplicities,
        "qm_simple_input": simple_input,
        "calc_type": str(calc_type),
        "qm_nprocs": resolved_qm_nprocs,
        "qm_maxcore": int(qm_maxcore),
    }


def calculate_atomic_self_energies_for_extxyz(
    extxyz_path: Path,
    workdir: Path,
    qm_executable_path: str,
    calc_type: str,
    n_core: int,
    qm_simple_input: str = "",
    qm_nprocs: Optional[int] = None,
    qm_maxcore: int = 2200,
    existing_self_energies: Dict[str, float] | None = None,
) -> Dict:
    return calculate_atomic_self_energies(
        symbols=detect_elements(extxyz_path),
        workdir=workdir,
        qm_executable_path=qm_executable_path,
        calc_type=calc_type,
        n_core=n_core,
        qm_simple_input=qm_simple_input,
        qm_nprocs=qm_nprocs,
        qm_maxcore=qm_maxcore,
        existing_self_energies=existing_self_energies,
    )


def _parse_existing(raw: str) -> Dict[str, float]:
    if not raw.strip():
        return {}
    path = Path(raw).expanduser()
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = json.loads(raw)
    if "self_energies" in data:
        data = data["self_energies"]
    return {str(symbol): float(value) for symbol, value in data.items()}


def _parse_args():
    parser = argparse.ArgumentParser(description="Calculate isolated-atom ORCA self energies.")
    parser.add_argument("-extxyz_path", required=True)
    parser.add_argument("-qm_executable_path", required=True)
    parser.add_argument("-calc_type", required=True)
    parser.add_argument("-n_core", type=int, required=True)
    parser.add_argument("-qm_nprocs", dest="qm_nprocs", type=int, default=None)
    parser.add_argument("-qm_maxcore", dest="qm_maxcore", type=int, default=2200)
    parser.add_argument("-output_json", required=True)
    parser.add_argument("-qm_simple_input", dest="qm_simple_input", default="")
    parser.add_argument("-existing_self_energies", default="")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_json = Path(args.output_json).resolve()
    result = calculate_atomic_self_energies_for_extxyz(
        extxyz_path=Path(args.extxyz_path).resolve(),
        workdir=output_json.parent,
        qm_executable_path=args.qm_executable_path,
        calc_type=args.calc_type,
        n_core=args.n_core,
        qm_simple_input=args.qm_simple_input,
        qm_nprocs=args.qm_nprocs,
        qm_maxcore=args.qm_maxcore,
        existing_self_energies=_parse_existing(args.existing_self_energies),
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
