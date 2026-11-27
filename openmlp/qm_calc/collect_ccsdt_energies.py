#!/usr/bin/env python3
"""Collect per-frame CCSD(T1) results into CSV and an energy-only extxyz."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--output-extxyz", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--expected", required=True, type=int)
    args = parser.parse_args()

    result_root = Path(args.result_root)
    records = []
    missing = []
    failed = []
    for index in range(args.expected):
        path = result_root / f"frame_{index:04d}.json"
        if not path.exists():
            missing.append(index)
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        records.append(record)
        if record.get("status") != "success":
            failed.append(index)

    csv_path = Path(args.output_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "frame_index", "label", "status", "energy_ev", "energy_hartree",
        "wall_minutes", "t1_diagnostic", "n_atoms", "nprocs",
        "maxcore_mb_per_process", "calculation_directory", "error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for record in sorted(records, key=lambda item: item["frame_index"]):
            writer.writerow(record)

    if missing or failed:
        print(f"Cannot assemble dataset: {len(missing)} missing and {len(failed)} failed frames")
        if missing:
            print("Missing indices:", ",".join(map(str, missing)))
        if failed:
            print("Failed indices:", ",".join(map(str, failed)))
        return 1

    source = read(args.dataset, index=":", format="extxyz")
    if len(source) != args.expected:
        raise RuntimeError(f"Expected {args.expected} source frames, found {len(source)}")

    output_path = Path(args.output_extxyz)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    by_index = {int(record["frame_index"]): record for record in records}
    for index, original in enumerate(source):
        record = by_index[index]
        label = str(record["label"])
        atoms = Atoms(
            symbols=original.get_chemical_symbols(),
            positions=original.positions,
            cell=original.cell,
            pbc=original.pbc,
        )
        atoms.info["label"] = label
        atoms.info["user_label"] = label
        atoms.info["frame_index"] = index
        atoms.info["ccsdt_t1_diagnostic"] = (
            float(record["t1_diagnostic"]) if record.get("t1_diagnostic") is not None else -1.0
        )
        atoms.calc = SinglePointCalculator(atoms, energy=float(record["energy_ev"]))
        write(output_path, atoms, format="extxyz", append=index > 0)

    minutes = [float(record["wall_minutes"]) for record in records]
    print(f"Wrote {len(source)} structures to {output_path}")
    print(f"Timing CSV: {csv_path}")
    print(f"Minutes: min={min(minutes):.3f}, mean={sum(minutes)/len(minutes):.3f}, max={max(minutes):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
