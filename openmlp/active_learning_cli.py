import argparse
import json
import sys
from pathlib import Path

from ase import Atoms
from ase.io import read, write

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 4: Active learning with NVT MD using two deployed NequIP models."
    )
    parser.add_argument(
        "--input-structure",
        default=str(Path(__file__).resolve().parent / "MgF2.xyz"),
        help="Starting structure for MD.",
    )
    parser.add_argument(
        "--model1-path",
        required=True,
        help="Path to deployed NNP1 model.",
    )
    parser.add_argument(
        "--model2-path",
        required=True,
        help="Path to deployed NNP2 model.",
    )
    parser.add_argument(
        "--output-extxyz",
        default=str(Path(__file__).resolve().parent / "al_selected_non_eq_geoms.extxyz"),
        help="Output extxyz path for selected conformers.",
    )
    parser.add_argument(
        "--last-frame-path",
        default="",
        help="Optional output path for saving the last MD frame.",
    )
    parser.add_argument("--md-steps", type=int, default=5000)
    parser.add_argument("--timestep-fs", type=float, default=1.0)
    parser.add_argument("--temperature-k", type=float, default=300.0)
    parser.add_argument("--friction", type=float, default=0.02)
    parser.add_argument("--energy-eval-interval", type=int, default=20)
    parser.add_argument("--structure-check-interval", type=int, default=20)
    parser.add_argument("--min-interatomic-distance", type=float, default=0.6)
    parser.add_argument("--max-distance-scale", type=float, default=2.5)
    parser.add_argument("--initial-bond-cutoff-scale", type=float, default=1.25)
    parser.add_argument("--bond-break-scale", type=float, default=2.0)
    parser.add_argument("--h-bond-break-scale", type=float, default=1.6)
    parser.add_argument("--recovery-stride-steps", type=int, default=10)
    parser.add_argument(
        "--disable-recovery",
        action="store_true",
        help="Disable fallback frame selection from stable pre-failure trajectory.",
    )
    parser.add_argument("--threshold-warmup-steps", type=int, default=500)
    parser.add_argument("--target-conformers", type=int, default=50)
    parser.add_argument("--rng-seed", type=int, default=123)
    parser.add_argument("--cycle-index", type=int, default=0)
    parser.add_argument("--attempt-index", type=int, default=1)
    parser.add_argument("--device", default="cuda", help="NequIP device for inference.")
    parser.add_argument(
        "--retry-until-target",
        action="store_true",
        help="Repeat AL MD with incremented RNG seed until target conformers are reached.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=200,
        help="Safety cap for retry attempts when --retry-until-target is enabled.",
    )
    parser.add_argument(
        "--result-json",
        default="",
        help="Optional JSON file path to write full AL result payload.",
    )
    return parser.parse_args()


def _read_atoms(path: Path) -> list[Atoms]:
    data = read(str(path), index=":")
    if isinstance(data, Atoms):
        return [data]
    return list(data)


def _append_extxyz(src: Path, dst: Path) -> int:
    if not src.exists():
        return 0
    atoms = _read_atoms(src)
    if not atoms:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    write(str(dst), atoms, format="extxyz", append=dst.exists())
    return len(atoms)


def _merge_int_maps(accumulator: dict, update: dict, mode: str = "sum") -> dict:
    merged = dict(accumulator)
    for key, value in (update or {}).items():
        key_str = str(key)
        if mode == "max":
            merged[key_str] = max(int(merged.get(key_str, 0)), int(value))
        else:
            merged[key_str] = int(merged.get(key_str, 0)) + int(value)
    return merged


def main():
    args = parse_args()
    from openmlp.graph import build_step4_graph

    app = build_step4_graph()
    output_path = Path(args.output_extxyz).resolve()
    if output_path.exists():
        output_path.unlink()

    target = int(args.target_conformers)
    if target < 1:
        raise ValueError("--target-conformers must be >= 1")

    if args.retry_until_target:
        total_selected = 0
        total_recovery = 0
        attempts = 0
        terminated_early_any = False
        termination_reasons = []
        last_result = {}
        per_molecule_targets = {}
        per_molecule_selected = {}
        per_molecule_recovery = {}
        while total_selected < target:
            attempts += 1
            if attempts > int(args.max_attempts):
                raise RuntimeError(
                    f"AL retry reached max attempts ({args.max_attempts}) before target={target}. "
                    f"selected={total_selected}"
            )
            remaining = target - total_selected
            attempt_output = output_path.with_name(f"{output_path.stem}.attempt_{attempts:03d}.extxyz")
            payload = {
                "al_input_structure": args.input_structure,
                "al_model1_path": args.model1_path,
                "al_model2_path": args.model2_path,
                "al_output_extxyz": str(attempt_output),
                "al_md_steps": args.md_steps,
                "al_timestep_fs": args.timestep_fs,
                "al_temperature_k": args.temperature_k,
                "al_friction": args.friction,
                "al_energy_eval_interval": args.energy_eval_interval,
                "al_structure_check_interval": args.structure_check_interval,
                "al_min_interatomic_distance": args.min_interatomic_distance,
                "al_max_distance_scale": args.max_distance_scale,
                "al_initial_bond_cutoff_scale": args.initial_bond_cutoff_scale,
                "al_bond_break_scale": args.bond_break_scale,
                "al_h_bond_break_scale": args.h_bond_break_scale,
                "al_recovery_stride_steps": args.recovery_stride_steps,
                "al_recovery_enabled": not args.disable_recovery,
                "al_threshold_warmup_steps": args.threshold_warmup_steps,
                "al_target_conformers": remaining,
                "al_rng_seed": args.rng_seed + attempts - 1,
                "al_cycle_index": args.cycle_index,
                "al_attempt_index": attempts,
                "al_device": args.device,
            }
            last_result = app.invoke(payload)
            selected_now = int(last_result.get("al_selected_count", 0))
            recovery_now = int(last_result.get("al_recovery_selected_count", 0))
            if selected_now > 0:
                appended = _append_extxyz(attempt_output, output_path)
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
            terminated_early = bool(last_result.get("al_terminated_early", False))
            if terminated_early:
                terminated_early_any = True
                reason = str(last_result.get("al_termination_reason", ""))
                if reason:
                    termination_reasons.append(reason)

        result = dict(last_result)
        result["al_output_extxyz"] = str(output_path)
        result["al_selected_count"] = total_selected
        result["al_recovery_selected_count"] = total_recovery
        result["al_per_molecule_targets"] = per_molecule_targets
        result["al_per_molecule_selected_counts"] = per_molecule_selected
        result["al_per_molecule_recovery_counts"] = per_molecule_recovery
        result["al_terminated_early"] = terminated_early_any
        result["al_termination_reason"] = " | ".join(termination_reasons[-3:])
        result["al_attempts"] = attempts
        result["notes"] = (
            f"AL retry mode finished in {attempts} attempts. "
            f"Selected {total_selected}/{target} conformers. "
            + str(last_result.get("notes", ""))
        )
    else:
        payload = {
                "al_input_structure": args.input_structure,
                "al_model1_path": args.model1_path,
                "al_model2_path": args.model2_path,
                "al_output_extxyz": args.output_extxyz,
                "al_md_steps": args.md_steps,
                "al_timestep_fs": args.timestep_fs,
                "al_temperature_k": args.temperature_k,
                "al_friction": args.friction,
                "al_energy_eval_interval": args.energy_eval_interval,
                "al_structure_check_interval": args.structure_check_interval,
                "al_min_interatomic_distance": args.min_interatomic_distance,
                "al_max_distance_scale": args.max_distance_scale,
                "al_initial_bond_cutoff_scale": args.initial_bond_cutoff_scale,
                "al_bond_break_scale": args.bond_break_scale,
                "al_h_bond_break_scale": args.h_bond_break_scale,
                "al_recovery_stride_steps": args.recovery_stride_steps,
                "al_recovery_enabled": not args.disable_recovery,
                "al_threshold_warmup_steps": args.threshold_warmup_steps,
                "al_target_conformers": args.target_conformers,
                "al_rng_seed": args.rng_seed,
                "al_cycle_index": args.cycle_index,
                "al_attempt_index": args.attempt_index,
                "al_device": args.device,
        }
        if args.last_frame_path:
            payload["al_last_frame_path"] = args.last_frame_path
        result = app.invoke(payload)
    print(result["notes"])
    print("Selected:", result.get("al_selected_count", 0))
    print("Recovery-selected:", result.get("al_recovery_selected_count", 0))
    print("Threshold:", result.get("al_threshold", 0.0))
    print("Terminated early:", result.get("al_terminated_early", False))
    print("Termination reason:", result.get("al_termination_reason", ""))
    print("Output:", result.get("al_output_extxyz", "N/A"))
    if result.get("al_last_frame_path"):
        print("Last frame:", result.get("al_last_frame_path"))
    if args.result_json:
        result_path = Path(args.result_json).resolve()
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("Result JSON:", result_path)


if __name__ == "__main__":
    main()
