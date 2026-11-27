"""Shared resume bookkeeping for QM stages (accepted and quarantine outputs)."""
from functools import wraps
import csv
import fcntl
import inspect
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from ase.io import read, write


def _frames(path):
    if not path.exists() or not path.stat().st_size:
        return {}
    frames = {}
    for atoms in read(str(path), index=":"):
        label = str(atoms.info.get("label", "")).strip()
        if not label or label in frames:
            raise ValueError(f"Missing or duplicate QM label in {path}: {label!r}")
        frames[label] = atoms
    return frames


def inspect_qm_resume(input_path, output_path, require_gbw=False):
    input_path, output_path = Path(input_path), Path(output_path)
    inputs = _frames(input_path)
    if not inputs:
        raise ValueError(f"Empty QM input: {input_path}")
    accepted = _frames(output_path)
    quarantine = _frames(output_path.with_name("quarantine_" + output_path.name))
    overlap = accepted.keys() & quarantine.keys()
    if overlap:
        raise ValueError(f"Labels occur in both accepted and quarantine outputs: {sorted(overlap)}")
    for label in inputs.keys() & (accepted.keys() | quarantine.keys()):
        old = accepted.get(label, quarantine.get(label))
        new = inputs[label]
        if (old.get_chemical_symbols() != new.get_chemical_symbols()
                or not np.allclose(old.positions, new.positions, rtol=0, atol=1e-7)):
            raise ValueError(f"QM resume input geometry changed for {label}; use a new work directory")
    missing_gbw = []
    if require_gbw:
        run_dir = output_path.parent / f"run_{output_path.stem}"
        missing_gbw = [label for label in inputs.keys() & accepted.keys()
                       if not (run_dir / f"initial_{label.split('_')[0]}.gbw").is_file()
                       or (run_dir / f"initial_{label.split('_')[0]}.gbw").stat().st_size == 0]
    completed = [label for label in inputs if label in accepted and label not in missing_gbw]
    quarantined = [label for label in inputs if label in quarantine and not require_gbw]
    processed = set(completed + quarantined)
    missing = [label for label in inputs if label not in processed]
    return dict(complete=len(completed) == len(inputs), input_count=len(inputs),
                completed_count=len(completed), completed_labels=completed,
                missing_count=len(missing), missing_labels=missing,
                quarantined_labels=quarantined, quarantined_count=len(quarantined),
                missing_gbw_labels=missing_gbw,
                extra_count=len(accepted.keys() - inputs.keys()),
                success_fraction=len(completed) / len(inputs))


def _backup(path):
    index = 0
    target = path.with_name(path.name + ".before_resume")
    while target.exists():
        index += 1
        target = path.with_name(path.name + f".before_resume.{index}")
    shutil.copy2(path, target)


def prepare_qm_resume(workdir, input_path, output_path, require_gbw=False):
    """Call only under guarded_qm, after earlier workers have stopped."""
    workdir, output_path = Path(workdir), Path(output_path)
    state = inspect_qm_resume(input_path, output_path, require_gbw)
    # Recompute preflight frames whose GBW is missing without duplicate output labels.
    if state["missing_gbw_labels"]:
        frames = _frames(output_path)
        _backup(output_path)
        keep = [atoms for label, atoms in frames.items() if label not in state["missing_gbw_labels"]]
        if keep:
            write(str(output_path), keep, format="extxyz")
        else:
            output_path.unlink()
    csv_path = output_path.with_suffix(".csv")
    if csv_path.exists():
        _backup(csv_path)
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["FileNames"])
        writer.writerows([label] for label in state["completed_labels"] + state["quarantined_labels"])
    for pattern in ("qm_job_*.ok", "qm_job_*.fail"):
        for marker in workdir.glob(pattern):
            marker.unlink()
    print(f"QM resume: accepted={state['completed_count']}, quarantined={state['quarantined_count']}, retry={state['missing_count']}")
    return state


def _check_active_jobs(workdir, slurm_required):
    if not shutil.which("squeue"):
        if slurm_required or (workdir / "slurm_scripts").exists():
            raise RuntimeError("Cannot verify earlier QM Slurm jobs: squeue is unavailable")
        return
    result = subprocess.run(["squeue", "-h", "-u", str(os.getuid()), "-o", "%i|%Z"],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"Cannot verify earlier QM Slurm jobs: {result.stderr}")
    active = []
    for line in result.stdout.splitlines():
        job, sep, directory = line.strip().partition("|")
        if sep and job != os.environ.get("SLURM_JOB_ID") and Path(directory).resolve() == workdir:
            active.append(job)
    if active:
        raise RuntimeError(f"QM jobs are still active in {workdir}: {', '.join(active)}. Wait for them to finish before restarting; bookkeeping was not changed.")


def guarded_qm(function):
    """Serialize orchestrators and refuse to reset claims while Slurm workers exist."""
    signature = inspect.signature(function)
    @wraps(function)
    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        state = bound.arguments.get("state")
        if state is not None:
            workdir = Path(state.get("qm_workdir", Path(state["qm_input_extxyz"]).parent)).resolve()
        else:
            workdir = Path(bound.arguments["qm_workdir"]).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        with (workdir / ".qm_resume.lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another QM controller is active in {workdir}") from exc
            _check_active_jobs(workdir, state is None)
            return function(*args, **kwargs)
    return wrapper
