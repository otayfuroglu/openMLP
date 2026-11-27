from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write


def normalize_self_energies(symbols_selfenergy_pair: Dict[str, float]) -> Dict[str, float]:
    if not isinstance(symbols_selfenergy_pair, dict) or not symbols_selfenergy_pair:
        raise ValueError("symbols_selfenergy_pair must be a non-empty mapping.")
    return {str(symbol): float(value) for symbol, value in symbols_selfenergy_pair.items()}


def get_self_energy(atoms: Atoms, symbols_selfenergy_pair: Dict[str, float]) -> float:
    normalized = normalize_self_energies(symbols_selfenergy_pair)
    counts = Counter(atoms.get_chemical_symbols())
    missing = sorted(symbol for symbol in counts if symbol not in normalized)
    if missing:
        raise KeyError(
            "Missing atomic self energies for symbols: " + ", ".join(missing)
        )
    return sum(counts[symbol] * normalized[symbol] for symbol in counts)


def get_cohesive_energy(
    atoms: Atoms,
    symbols_selfenergy_pair: Dict[str, float],
    per_atom: bool = False,
) -> float:
    cohesive_energy = float(atoms.get_potential_energy()) - get_self_energy(
        atoms,
        symbols_selfenergy_pair,
    )
    if per_atom:
        cohesive_energy /= len(atoms)
    return cohesive_energy


def convert_atoms_to_cohesive_energy(
    atoms: Atoms,
    symbols_selfenergy_pair: Dict[str, float],
    per_atom: bool = False,
) -> Atoms:
    converted = atoms.copy()
    forces = atoms.get_forces()
    cohesive_energy = get_cohesive_energy(
        atoms,
        symbols_selfenergy_pair=symbols_selfenergy_pair,
        per_atom=per_atom,
    )
    converted.calc = SinglePointCalculator(
        converted,
        energy=cohesive_energy,
        forces=forces,
    )
    converted.info["cohesive_energy_per_atom"] = bool(per_atom)
    return converted


def convert_extxyz_to_cohesive_energy(
    extxyz_path: Path,
    output_path: Path,
    symbols_selfenergy_pair: Dict[str, float],
    per_atom: bool = False,
) -> Path:
    atoms_data = read(str(extxyz_path), index=":")
    atoms_list: Iterable[Atoms]
    if isinstance(atoms_data, Atoms):
        atoms_list = [atoms_data]
    else:
        atoms_list = list(atoms_data)

    converted: List[Atoms] = [
        convert_atoms_to_cohesive_energy(
            atoms,
            symbols_selfenergy_pair=symbols_selfenergy_pair,
            per_atom=per_atom,
        )
        for atoms in atoms_list
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    write(str(output_path), converted, format="extxyz")
    return output_path


def _parse_args():
    parser = argparse.ArgumentParser(description="Convert extxyz total energies to cohesive energies.")
    parser.add_argument("-extxyz_path", type=str, required=True)
    parser.add_argument("-symbols_selfenergy_pair", type=str, required=True)
    parser.add_argument(
        "--per-atom",
        action="store_true",
        help="Write cohesive energy per atom instead of total cohesive energy.",
    )
    parser.add_argument("-output_path", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    extxyz_path = Path(args.extxyz_path).resolve()
    if args.output_path:
        output_path = Path(args.output_path).resolve()
    else:
        output_path = extxyz_path.with_name(f"cohesive_{extxyz_path.name}")
    convert_extxyz_to_cohesive_energy(
        extxyz_path=extxyz_path,
        output_path=output_path,
        symbols_selfenergy_pair=json.loads(args.symbols_selfenergy_pair),
        per_atom=args.per_atom,
    )


if __name__ == "__main__":
    main()
