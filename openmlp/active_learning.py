from pathlib import Path
from typing import List, Optional

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.units import fs
from tqdm import tqdm

from openmlp.state import PipelineState


def _load_nequip_calculator(model_path: Path, device: str):
    try:
        from nequip.ase import NequIPCalculator
    except Exception as exc:
        raise ImportError(
            "Failed to import nequip ASE calculator. Install NequIP in this environment."
        ) from exc
    return NequIPCalculator.from_deployed_model(model_path=str(model_path), device=device)


def _resolve_model_paths(state: PipelineState) -> tuple[Path, Path]:
    model1 = state.get("al_model1_path")
    model2 = state.get("al_model2_path")
    deployed_paths = state.get("deployed_model_paths", [])
    if not model1 and len(deployed_paths) >= 1:
        model1 = deployed_paths[0]
    if not model2 and len(deployed_paths) >= 2:
        model2 = deployed_paths[1]
    if not model1 or not model2:
        raise ValueError("Provide al_model1_path and al_model2_path, or deployed_model_paths with two models.")
    model1_path = Path(model1).resolve()
    model2_path = Path(model2).resolve()
    if not model1_path.exists():
        raise FileNotFoundError(f"Model 1 not found: {model1_path}")
    if not model2_path.exists():
        raise FileNotFoundError(f"Model 2 not found: {model2_path}")
    return model1_path, model2_path


def _pair_distance_stats(atoms: Atoms) -> tuple[float, float]:
    distances = atoms.get_all_distances(mic=True)
    non_zero = distances[distances > 0.0]
    if non_zero.size == 0:
        return 0.0, 0.0
    return float(np.min(non_zero)), float(np.max(non_zero))


def _reference_bonds(atoms: Atoms, cutoff_scale: float) -> List[tuple[int, int, float, bool]]:
    bonds: List[tuple[int, int, float, bool]] = []
    numbers = atoms.get_atomic_numbers()
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            radii_sum = float(covalent_radii[numbers[i]] + covalent_radii[numbers[j]])
            if radii_sum <= 0.0:
                continue
            distance = float(atoms.get_distance(i, j, mic=True))
            if distance <= cutoff_scale * radii_sum:
                involves_h = numbers[i] == 1 or numbers[j] == 1
                bonds.append((i, j, distance, involves_h))
    return bonds


def _check_bond_integrity(
    atoms: Atoms,
    reference_bonds: List[tuple[int, int, float, bool]],
    bond_break_scale: float,
    h_bond_break_scale: float,
) -> Optional[str]:
    for i, j, reference_distance, involves_h in reference_bonds:
        current_distance = float(atoms.get_distance(i, j, mic=True))
        scale = h_bond_break_scale if involves_h else bond_break_scale
        max_allowed = reference_distance * scale
        if current_distance > max_allowed:
            symbol_i = atoms[i].symbol
            symbol_j = atoms[j].symbol
            return (
                f"Bond break detected: {symbol_i}{i}-{symbol_j}{j} distance "
                f"{current_distance:.4f} A > allowed {max_allowed:.4f} A "
                f"(initial {reference_distance:.4f} A)."
            )
    return None


def _check_structure_health(
    atoms: Atoms,
    initial_max_distance: float,
    min_interatomic_distance: float,
    max_distance_scale: float,
    reference_bonds: Optional[List[tuple[int, int, float, bool]]] = None,
    bond_break_scale: float = 2.0,
    h_bond_break_scale: float = 1.6,
) -> Optional[str]:
    positions = atoms.get_positions()
    if not np.all(np.isfinite(positions)):
        return "Detected non-finite atomic positions (NaN/Inf)."

    min_dist, max_dist = _pair_distance_stats(atoms)
    if min_dist > 0.0 and min_dist < min_interatomic_distance:
        return (
            f"Structure collapse detected: minimum interatomic distance {min_dist:.4f} A "
            f"< threshold {min_interatomic_distance:.4f} A."
        )

    max_allowed = initial_max_distance * max_distance_scale
    if max_dist > max_allowed:
        return (
            f"Structure explosion detected: maximum interatomic distance {max_dist:.4f} A "
            f"> threshold {max_allowed:.4f} A."
        )

    if reference_bonds:
        bond_reason = _check_bond_integrity(
            atoms=atoms,
            reference_bonds=reference_bonds,
            bond_break_scale=bond_break_scale,
            h_bond_break_scale=h_bond_break_scale,
        )
        if bond_reason:
            return bond_reason
    return None


def _run_active_learning_single(
    atoms: Atoms,
    output_path: Path,
    last_frame_path: Optional[Path],
    calc1,
    calc2,
    molecule_label: str,
    molecule_index: int,
    cycle_index: int,
    attempt_index: int,
    target_conformers: int,
    md_steps: int,
    timestep_fs: float,
    temperature_k: float,
    friction: float,
    eval_interval: int,
    check_interval: int,
    min_interatomic_distance: float,
    max_distance_scale: float,
    initial_bond_cutoff_scale: float,
    bond_break_scale: float,
    h_bond_break_scale: float,
    recovery_stride_steps: int,
    recovery_enabled: bool,
    warmup_steps: int,
    rng_seed: int,
) -> dict:
    np.random.seed(rng_seed)
    _, initial_max_distance = _pair_distance_stats(atoms)
    reference_bonds = _reference_bonds(atoms, cutoff_scale=initial_bond_cutoff_scale)
    atoms.calc = calc1

    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_k)
    Stationary(atoms)
    ZeroRotation(atoms)

    dyn = Langevin(atoms, timestep_fs * fs, temperature_K=temperature_k, friction=friction)

    uncertainties: List[float] = []
    warmup_uncertainties: List[float] = []
    selected_count = 0
    recovery_selected_count = 0
    skipped_unstable_count = 0
    label_counter = 0
    threshold: Optional[float] = None
    terminated_early = False
    termination_reason = ""
    selected_steps = set()
    stable_frames: List[tuple[int, Atoms]] = []

    progress = tqdm(range(1, md_steps + 1), desc=f"AL NVT MD [{molecule_label}]", unit="step")
    for step in progress:
        dyn.run(1)

        if step % check_interval == 0:
            health_reason = _check_structure_health(
                atoms=atoms,
                initial_max_distance=initial_max_distance,
                min_interatomic_distance=min_interatomic_distance,
                max_distance_scale=max_distance_scale,
                reference_bonds=reference_bonds,
                bond_break_scale=bond_break_scale,
                h_bond_break_scale=h_bond_break_scale,
            )
            if health_reason:
                terminated_early = True
                termination_reason = f"Terminated at step {step}. {health_reason}"
                progress.set_postfix(status="terminated", reason="structure_unstable")
                break

        if step % recovery_stride_steps == 0:
            recovery_health_reason = _check_structure_health(
                atoms=atoms,
                initial_max_distance=initial_max_distance,
                min_interatomic_distance=min_interatomic_distance,
                max_distance_scale=max_distance_scale,
                reference_bonds=reference_bonds,
                bond_break_scale=bond_break_scale,
                h_bond_break_scale=h_bond_break_scale,
            )
            if recovery_health_reason is None:
                stable_frames.append((step, atoms.copy()))

        if step % eval_interval != 0:
            continue

        energy1 = float(atoms.get_potential_energy())
        if not np.isfinite(energy1):
            terminated_early = True
            termination_reason = f"Terminated at step {step}. Model 1 energy is non-finite."
            progress.set_postfix(status="terminated", reason="nonfinite_energy")
            break
        atoms2 = atoms.copy()
        atoms2.calc = calc2
        energy2 = float(atoms2.get_potential_energy())
        if not np.isfinite(energy2):
            terminated_early = True
            termination_reason = f"Terminated at step {step}. Model 2 energy is non-finite."
            progress.set_postfix(status="terminated", reason="nonfinite_energy")
            break
        uncertainty = abs(energy1 - energy2)
        uncertainties.append(uncertainty)

        if step <= warmup_steps:
            warmup_uncertainties.append(uncertainty)
            continue

        if threshold is None:
            if warmup_uncertainties:
                threshold = float(np.mean(warmup_uncertainties))
            else:
                threshold = uncertainty

        if uncertainty >= threshold:
            chosen = atoms.copy()
            selected_health_reason = _check_structure_health(
                atoms=chosen,
                initial_max_distance=initial_max_distance,
                min_interatomic_distance=min_interatomic_distance,
                max_distance_scale=max_distance_scale,
                reference_bonds=reference_bonds,
                bond_break_scale=bond_break_scale,
                h_bond_break_scale=h_bond_break_scale,
            )
            if selected_health_reason is not None:
                skipped_unstable_count += 1
                progress.set_postfix(
                    selected=selected_count,
                    skipped_unstable=skipped_unstable_count,
                    threshold=f"{threshold:.5f}",
                )
                continue
            if bool(atoms.info.get("openmlp_missing_source_label", False)):
                chosen.info["openmlp_missing_source_label"] = True
            chosen.info["al_uncertainty"] = uncertainty
            chosen.info["al_threshold"] = threshold
            chosen.info["al_energy_model1"] = energy1
            chosen.info["al_energy_model2"] = energy2
            chosen.info["label"] = (
                f"{molecule_label}_al_c{cycle_index:03d}_a{attempt_index:03d}_"
                f"m{molecule_index:03d}_{step:06d}_{label_counter:06d}"
            )
            label_counter += 1
            write(str(output_path), chosen, format="extxyz", append=True)
            selected_count += 1
            selected_steps.add(step)
            progress.set_postfix(
                selected=selected_count,
                threshold=f"{threshold:.5f}",
                uncertainty=f"{uncertainty:.5f}",
            )
            if selected_count >= target_conformers:
                break

    if terminated_early and recovery_enabled and selected_count < target_conformers:
        needed = target_conformers - selected_count
        for frame_step, frame_atoms in reversed(stable_frames):
            if needed <= 0:
                break
            if frame_step in selected_steps:
                continue
            if bool(atoms.info.get("openmlp_missing_source_label", False)):
                frame_atoms.info["openmlp_missing_source_label"] = True
            frame_atoms.info["label"] = (
                f"{molecule_label}_recovery_c{cycle_index:03d}_a{attempt_index:03d}_"
                f"m{molecule_index:03d}_{frame_step:06d}_{label_counter:06d}"
            )
            label_counter += 1
            write(str(output_path), frame_atoms, format="extxyz", append=True)
            selected_steps.add(frame_step)
            selected_count += 1
            recovery_selected_count += 1
            needed -= 1

    if threshold is None:
        threshold = float(np.mean(warmup_uncertainties)) if warmup_uncertainties else 0.0

    saved_last_frame_path = ""
    if terminated_early and last_frame_path is not None:
        final_atoms = atoms.copy()
        if bool(atoms.info.get("openmlp_missing_source_label", False)):
            final_atoms.info["openmlp_missing_source_label"] = True
        final_atoms.info["al_terminated_early"] = terminated_early
        final_atoms.info["al_selected_count"] = selected_count
        final_atoms.info["al_threshold"] = threshold
        write(str(last_frame_path), final_atoms, format="extxyz", append=last_frame_path.exists())
        saved_last_frame_path = str(last_frame_path)

    if terminated_early:
        note = (
            f"AL MD terminated early for {molecule_label}. "
            f"Selected {selected_count}/{target_conformers} conformers. "
            f"Threshold={threshold:.6f}. Warning: {termination_reason} "
            f"Recovery-selected={recovery_selected_count}. "
            f"Skipped-unstable={skipped_unstable_count}."
        )
    else:
        note = (
            f"AL MD finished for {molecule_label}. "
            f"Selected {selected_count}/{target_conformers} conformers. "
            f"Threshold={threshold:.6f}. Skipped-unstable={skipped_unstable_count}."
        )

    return {
        "al_molecule_label": molecule_label,
        "al_molecule_index": molecule_index,
        "al_output_extxyz": str(output_path),
        "al_last_frame_path": saved_last_frame_path,
        "al_threshold": threshold,
        "al_selected_count": selected_count,
        "al_recovery_selected_count": recovery_selected_count,
        "al_uncertainties": uncertainties,
        "al_terminated_early": terminated_early,
        "al_termination_reason": termination_reason,
        "notes": note,
    }


def _distribute_targets(total_target: int, n_molecules: int) -> List[int]:
    base = total_target // n_molecules
    remainder = total_target % n_molecules
    return [base + (1 if i < remainder else 0) for i in range(n_molecules)]


def active_learning_node(state: PipelineState) -> PipelineState:
    input_structure = state.get("al_input_structure") or state.get("input_structure")
    if not input_structure:
        raise ValueError("al_input_structure is required (or provide input_structure).")
    input_path = Path(input_structure).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"AL input structure not found: {input_path}")

    model1_path, model2_path = _resolve_model_paths(state)
    output_path = Path(state.get("al_output_extxyz", "outputs/al_selected_non_eq_geoms.extxyz")).resolve()
    last_frame_raw = str(state.get("al_last_frame_path", "") or "").strip()
    save_last_frame = bool(state.get("al_save_last_frame", bool(last_frame_raw)))
    last_frame_path = Path(last_frame_raw).resolve() if save_last_frame and last_frame_raw else None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if last_frame_path is not None:
        last_frame_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    if last_frame_path is not None and last_frame_path.exists():
        last_frame_path.unlink()

    md_steps = int(state.get("al_md_steps", 2000))
    timestep_fs = float(state.get("al_timestep_fs", 1.0))
    temperature_k = float(state.get("al_temperature_k", 300.0))
    friction = float(state.get("al_friction", 0.02))
    eval_interval = int(state.get("al_energy_eval_interval", 20))
    check_interval = int(state.get("al_structure_check_interval", 20))
    min_interatomic_distance = float(state.get("al_min_interatomic_distance", 0.6))
    max_distance_scale = float(state.get("al_max_distance_scale", 2.5))
    initial_bond_cutoff_scale = float(state.get("al_initial_bond_cutoff_scale", 1.25))
    bond_break_scale = float(state.get("al_bond_break_scale", 2.0))
    h_bond_break_scale = float(state.get("al_h_bond_break_scale", 1.6))
    recovery_stride_steps = int(state.get("al_recovery_stride_steps", 10))
    recovery_enabled = bool(state.get("al_recovery_enabled", True))
    warmup_steps = int(state.get("al_threshold_warmup_steps", 500))
    target_conformers = int(state.get("al_target_conformers", 50))
    rng_seed = int(state.get("al_rng_seed", 123))
    device = state.get("al_device", "cuda")
    cycle_index = int(state.get("al_cycle_index", 0))
    attempt_index = int(state.get("al_attempt_index", 1))

    if md_steps < 1:
        raise ValueError("al_md_steps must be >= 1.")
    if eval_interval < 1:
        raise ValueError("al_energy_eval_interval must be >= 1.")
    if check_interval < 1:
        raise ValueError("al_structure_check_interval must be >= 1.")
    if warmup_steps < 1:
        raise ValueError("al_threshold_warmup_steps must be >= 1.")
    if target_conformers < 1:
        raise ValueError("al_target_conformers must be >= 1.")
    if recovery_stride_steps < 1:
        raise ValueError("al_recovery_stride_steps must be >= 1.")
    if initial_bond_cutoff_scale <= 0:
        raise ValueError("al_initial_bond_cutoff_scale must be > 0.")
    if bond_break_scale <= 1.0:
        raise ValueError("al_bond_break_scale must be > 1.0.")
    if h_bond_break_scale <= 1.0:
        raise ValueError("al_h_bond_break_scale must be > 1.0.")

    calc1 = _load_nequip_calculator(model1_path, device=device)
    calc2 = _load_nequip_calculator(model2_path, device=device)
    input_atoms = read(str(input_path), index=":")
    atoms_list = [input_atoms] if isinstance(input_atoms, Atoms) else list(input_atoms)
    if not atoms_list:
        raise ValueError(f"No structures found for AL input: {input_path}")

    targets = _distribute_targets(target_conformers, len(atoms_list))
    all_uncertainties: List[float] = []
    per_molecule_counts: dict[str, int] = {}
    per_molecule_recovery_counts: dict[str, int] = {}
    total_selected = 0
    total_recovery = 0
    terminated_any = False
    termination_reasons: List[str] = []
    thresholds: List[float] = []
    notes: List[str] = []
    saved_last_frame_path = ""

    for idx, (base_atoms, per_target) in enumerate(zip(atoms_list, targets)):
        if per_target < 1:
            continue
        source_missing_label = "label" not in base_atoms.info
        molecule_label = str(base_atoms.info.get("label", f"{input_path.stem}_m{idx:03d}"))
        run_atoms = base_atoms.copy()
        if source_missing_label and len(atoms_list) > 1:
            run_atoms.info["openmlp_missing_source_label"] = True
        result = _run_active_learning_single(
            atoms=run_atoms,
            output_path=output_path,
            last_frame_path=last_frame_path,
            calc1=calc1,
            calc2=calc2,
            molecule_label=molecule_label,
            molecule_index=idx,
            cycle_index=cycle_index,
            attempt_index=attempt_index,
            target_conformers=per_target,
            md_steps=md_steps,
            timestep_fs=timestep_fs,
            temperature_k=temperature_k,
            friction=friction,
            eval_interval=eval_interval,
            check_interval=check_interval,
            min_interatomic_distance=min_interatomic_distance,
            max_distance_scale=max_distance_scale,
            initial_bond_cutoff_scale=initial_bond_cutoff_scale,
            bond_break_scale=bond_break_scale,
            h_bond_break_scale=h_bond_break_scale,
            recovery_stride_steps=recovery_stride_steps,
            recovery_enabled=recovery_enabled,
            warmup_steps=warmup_steps,
            rng_seed=rng_seed + idx,
        )
        total_selected += int(result.get("al_selected_count", 0))
        total_recovery += int(result.get("al_recovery_selected_count", 0))
        mol_label = str(result.get("al_molecule_label", f"{input_path.stem}_m{idx:03d}"))
        per_molecule_counts[mol_label] = int(result.get("al_selected_count", 0))
        per_molecule_recovery_counts[mol_label] = int(result.get("al_recovery_selected_count", 0))
        all_uncertainties.extend(result.get("al_uncertainties", []))
        thresholds.append(float(result.get("al_threshold", 0.0)))
        notes.append(str(result.get("notes", "")))
        if bool(result.get("al_terminated_early", False)):
            terminated_any = True
            reason = str(result.get("al_termination_reason", ""))
            if reason:
                termination_reasons.append(reason)
        last_path = str(result.get("al_last_frame_path", ""))
        if last_path:
            saved_last_frame_path = last_path

    aggregate_threshold = float(np.mean(thresholds)) if thresholds else 0.0
    aggregate_note = (
        f"AL finished for {len(atoms_list)} molecules. "
        f"Target={target_conformers}, selected={total_selected}, recovery={total_recovery}. "
        f"Per-molecule targets={targets}."
    )
    if notes:
        aggregate_note += " " + " | ".join(notes[-3:])

    return {
        "al_output_extxyz": str(output_path),
        "al_last_frame_path": saved_last_frame_path,
        "al_threshold": aggregate_threshold,
        "al_selected_count": total_selected,
        "al_recovery_selected_count": total_recovery,
        "al_per_molecule_selected_counts": per_molecule_counts,
        "al_per_molecule_recovery_counts": per_molecule_recovery_counts,
        "al_per_molecule_targets": {
            str(atoms_list[i].info.get("label", f"{input_path.stem}_m{i:03d}")): int(targets[i])
            for i in range(len(atoms_list))
        },
        "al_uncertainties": all_uncertainties,
        "al_terminated_early": terminated_any,
        "al_termination_reason": " | ".join(termination_reasons[-3:]),
        "notes": aggregate_note,
    }
