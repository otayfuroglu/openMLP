#!/usr/bin/env python3
"""Run one restartable ORCA DLPNO-CCSD(T1) energy calculation."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import time
from pathlib import Path

from ase.io import read
from ase.units import Hartree


ENERGY_RE = re.compile(
    r"FINAL SINGLE POINT ENERGY\s+([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)"
)
T1_PATTERNS = (
    re.compile(r"T1\s+diagnostic\s*[:=]\s*([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)", re.I),
    re.compile(r"T1Diag(?:nostic)?\s*[:=]\s*([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)", re.I),
)


def safe_label(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "frame"


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def parse_energy(output: str) -> float:
    matches = ENERGY_RE.findall(output)
    if not matches:
        raise RuntimeError("FINAL SINGLE POINT ENERGY was not found in ORCA output")
    energy_hartree = float(matches[-1])
    energy_ev = energy_hartree * Hartree
    if not math.isfinite(energy_ev):
        raise RuntimeError("ORCA energy is not finite")
    return energy_ev


def parse_t1(output: str) -> float | None:
    for pattern in T1_PATTERNS:
        matches = pattern.findall(output)
        if matches:
            value = float(matches[-1])
            return value if math.isfinite(value) else None
    return None


def write_orca_input(path: Path, atoms, args: argparse.Namespace) -> None:
    keywords = (
        "DLPNO-CCSD(T1) TightPNO RIJCOSX def2-TZVP def2-TZVP/C def2/J "
        "VeryTightSCF MINIPRINT NOPRINTMOS NoKeepInts NOKEEPDENS"
    )
    lines = [
        f"! {keywords}",
        f"%maxcore {args.maxcore}",
        f"%pal nprocs {args.nprocs} end",
        "%scf",
        "  MaxIter 500",
        "  AutoTRAHIter 70",
        "end",
        "%mdci",
        "  MaxIter 100",
        "end",
        f"* xyz {args.charge} {args.multiplicity}",
    ]
    for symbol, position in zip(atoms.get_chemical_symbols(), atoms.positions):
        lines.append(f"  {symbol:<2s} {position[0]: .12f} {position[1]: .12f} {position[2]: .12f}")
    lines.extend(("*", ""))
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--orca", required=True)
    parser.add_argument("--nprocs", type=int, default=40)
    parser.add_argument("--maxcore", type=int, default=7000)
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--multiplicity", type=int, default=1)
    args = parser.parse_args()

    result_root = Path(args.result_root)
    result_root.mkdir(parents=True, exist_ok=True)
    result_path = result_root / f"frame_{args.index:04d}.json"
    previous = None
    if result_path.exists():
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        if previous.get("status") == "success":
            print(f"Frame {args.index} already completed in {previous.get('wall_minutes')} min")
            return 0

    atoms = read(args.dataset, index=args.index, format="extxyz")
    label = str(atoms.info.get("label", atoms.info.get("user_label", f"frame_{args.index:04d}")))
    attempt = int(previous.get("attempt", 0)) + 1 if previous else 1
    frame_dir = Path(args.work_root) / f"frame_{args.index:04d}_{safe_label(label)}"
    calc_dir = frame_dir / f"attempt_{attempt:02d}"
    calc_dir.mkdir(parents=True, exist_ok=True)
    inp_path = calc_dir / "orca.inp"
    out_path = calc_dir / "orca.out"
    err_path = calc_dir / "orca.err"
    write_orca_input(inp_path, atoms, args)

    started = time.time()
    payload = {
        "frame_index": args.index,
        "attempt": attempt,
        "label": label,
        "status": "running",
        "method": "DLPNO-CCSD(T1)/TightPNO/def2-TZVP",
        "n_atoms": len(atoms),
        "nprocs": args.nprocs,
        "maxcore_mb_per_process": args.maxcore,
        "started_unix": started,
        "calculation_directory": str(calc_dir),
    }
    write_json_atomic(result_path, payload)

    try:
        with out_path.open("w", encoding="utf-8") as stdout, err_path.open("w", encoding="utf-8") as stderr:
            completed = subprocess.run(
                [args.orca, inp_path.name],
                cwd=calc_dir,
                stdout=stdout,
                stderr=stderr,
                check=False,
            )
        elapsed_minutes = (time.time() - started) / 60.0
        output = out_path.read_text(encoding="utf-8", errors="replace")
        if completed.returncode != 0:
            raise RuntimeError(f"ORCA exited with return code {completed.returncode}")
        if "ORCA TERMINATED NORMALLY" not in output:
            raise RuntimeError("ORCA did not terminate normally")
        energy_ev = parse_energy(output)
        payload.update(
            status="success",
            return_code=completed.returncode,
            wall_minutes=elapsed_minutes,
            energy_ev=energy_ev,
            energy_hartree=energy_ev / Hartree,
            t1_diagnostic=parse_t1(output),
            finished_unix=time.time(),
        )
        write_json_atomic(result_path, payload)
        print(f"Completed frame {args.index} ({label}) in {elapsed_minutes:.3f} min")
        return 0
    except Exception as exc:
        payload.update(
            status="failed",
            return_code=locals().get("completed").returncode if "completed" in locals() else None,
            wall_minutes=(time.time() - started) / 60.0,
            error=str(exc),
            finished_unix=time.time(),
        )
        write_json_atomic(result_path, payload)
        print(f"Failed frame {args.index} ({label}): {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
