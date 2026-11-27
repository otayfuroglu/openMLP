#!/usr/bin/env python3
"""Analyze paired low-/high-level energies and forces in delta_labeled.extxyz."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read


ENERGY_KEYS = ("low_energy", "high_energy", "delta_energy")
FORCE_KEYS = ("low_forces", "high_forces", "delta_forces")
COLORS = {"low": "#3568b0", "high": "#d64f3c", "delta": "#4c9a5b"}


def _percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q))


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _style_axes(ax: plt.Axes) -> None:
    ax.grid(alpha=0.22, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def analyze(input_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = read(input_path, index=":")
    if not frames:
        raise ValueError(f"No structures found in {input_path}")

    for key in ENERGY_KEYS:
        if any(key not in atoms.info for atoms in frames):
            raise KeyError(f"Missing structure field: {key}")
    for key in FORCE_KEYS:
        if any(key not in atoms.arrays for atoms in frames):
            raise KeyError(f"Missing atom array: {key}")

    low_e = np.asarray([atoms.info["low_energy"] for atoms in frames], dtype=float)
    high_e = np.asarray([atoms.info["high_energy"] for atoms in frames], dtype=float)
    delta_e = high_e - low_e
    stored_delta_e = np.asarray([atoms.info["delta_energy"] for atoms in frames], dtype=float)

    low_f = np.concatenate([atoms.arrays["low_forces"] for atoms in frames])
    high_f = np.concatenate([atoms.arrays["high_forces"] for atoms in frames])
    delta_f = high_f - low_f
    stored_delta_f = np.concatenate([atoms.arrays["delta_forces"] for atoms in frames])
    force_arrays = {"low": low_f, "high": high_f, "delta": delta_f}
    force_magnitudes = {name: np.linalg.norm(values, axis=1) for name, values in force_arrays.items()}

    # Per-structure table, including diagnostics that make force outliers traceable.
    frame_rows: list[dict[str, object]] = []
    atom_offset = 0
    for index, atoms in enumerate(frames):
        n_atoms = len(atoms)
        row: dict[str, object] = {
            "frame": index,
            "label": atoms.info.get("label", ""),
            "n_atoms": n_atoms,
            "low_energy_eV": low_e[index],
            "high_energy_eV": high_e[index],
            "high_minus_low_energy_eV": delta_e[index],
        }
        for name in ("low", "high", "delta"):
            magnitudes = force_magnitudes[name][atom_offset : atom_offset + n_atoms]
            row[f"{name}_force_mean_magnitude_eV_per_A"] = float(np.mean(magnitudes))
            row[f"{name}_force_max_magnitude_eV_per_A"] = float(np.max(magnitudes))
        frame_rows.append(row)
        atom_offset += n_atoms

    frame_fields = list(frame_rows[0])
    _write_csv(output_dir / "per_frame_metrics.csv", frame_rows, frame_fields)

    # Energy difference: sequence view and distribution view.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    x = np.arange(len(frames))
    axes[0].scatter(x, delta_e, s=13, alpha=0.72, color=COLORS["delta"], edgecolors="none")
    axes[0].axhline(delta_e.mean(), color="black", linestyle="--", linewidth=1.3,
                    label=f"Mean = {delta_e.mean():.3f} eV")
    axes[0].set(xlabel="Structure index", ylabel="High − low energy (eV)",
                title="Energy difference for each structure")
    axes[0].legend(frameon=False)
    axes[1].hist(delta_e, bins="fd", color=COLORS["delta"], alpha=0.84, edgecolor="white")
    axes[1].axvline(np.median(delta_e), color="black", linestyle="--", linewidth=1.3,
                    label=f"Median = {np.median(delta_e):.3f} eV")
    axes[1].set(xlabel="High − low energy (eV)", ylabel="Number of structures",
                title="Distribution of energy differences")
    axes[1].legend(frameon=False)
    for ax in axes:
        _style_axes(ax)
    fig.suptitle(f"Low- vs high-level energy difference (n = {len(frames)})", fontsize=14)
    fig.savefig(output_dir / "01_energy_difference.png", dpi=300)
    plt.close(fig)

    # Absolute low- and high-level energy distributions.
    fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    combined_edges = np.histogram_bin_edges(np.concatenate([low_e, high_e]), bins=45)
    ax.hist(low_e, bins=combined_edges, alpha=0.68, color=COLORS["low"], label="Low level")
    ax.hist(high_e, bins=combined_edges, alpha=0.68, color=COLORS["high"], label="High level")
    ax.axvline(low_e.mean(), color=COLORS["low"], linestyle="--", linewidth=1.4)
    ax.axvline(high_e.mean(), color=COLORS["high"], linestyle="--", linewidth=1.4)
    ax.set(xlabel="Total energy (eV)", ylabel="Number of structures",
           title="Low- and high-level total-energy distributions")
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.legend(frameon=False)
    _style_axes(ax)
    fig.savefig(output_dir / "02_energy_distributions.png", dpi=300)
    plt.close(fig)

    # Force distributions: a robust central component view plus a full-range magnitude view.
    central_limit = max(_percentile(np.abs(low_f.ravel()), 99.5),
                        _percentile(np.abs(high_f.ravel()), 99.5))
    central_limit = max(central_limit, 1e-8)
    central_edges = np.linspace(-central_limit, central_limit, 181)
    positive_magnitudes = np.concatenate(
        [values[values > 0] for values in force_magnitudes.values()]
    )
    log_edges = np.logspace(np.log10(positive_magnitudes.min()),
                            np.log10(positive_magnitudes.max()), 150)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for name, label in (("low", "Low level"), ("high", "High level"), ("delta", "High − low")):
        axes[0].hist(force_arrays[name].ravel(), bins=central_edges, density=True,
                     histtype="step", linewidth=1.6, color=COLORS[name], label=label)
        axes[1].hist(force_magnitudes[name], bins=log_edges, histtype="step",
                     linewidth=1.6, color=COLORS[name], label=label)
    axes[0].set(xlabel="Force component (eV/Å)", ylabel="Probability density",
                title="Force components (central 99.5% range)", xlim=(-central_limit, central_limit))
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set(xlabel="Force magnitude (eV/Å)", ylabel="Atom count",
                title="Force magnitudes (full range, log–log)")
    for ax in axes:
        ax.legend(frameon=False)
        _style_axes(ax)
    fig.suptitle(f"Force distributions ({sum(map(len, frames)):,} atoms)", fontsize=14)
    fig.savefig(output_dir / "03_force_distributions.png", dpi=300)
    plt.close(fig)

    summary_rows: list[dict[str, object]] = []
    for name, values in (("low_energy", low_e), ("high_energy", high_e),
                         ("high_minus_low_energy", delta_e)):
        summary_rows.append({
            "quantity": name, "count": values.size, "mean": float(values.mean()),
            "std": float(values.std(ddof=1)), "min": float(values.min()),
            "p25": _percentile(values, 25), "median": _percentile(values, 50),
            "p75": _percentile(values, 75), "p95": _percentile(values, 95),
            "p99": _percentile(values, 99), "max": float(values.max()), "unit": "eV",
        })
    for name, values in force_magnitudes.items():
        summary_rows.append({
            "quantity": f"{name}_force_magnitude", "count": values.size,
            "mean": float(values.mean()), "std": float(values.std(ddof=1)),
            "min": float(values.min()), "p25": _percentile(values, 25),
            "median": _percentile(values, 50), "p75": _percentile(values, 75),
            "p95": _percentile(values, 95), "p99": _percentile(values, 99),
            "max": float(values.max()), "unit": "eV/Angstrom",
        })
    summary_fields = ["quantity", "count", "mean", "std", "min", "p25", "median",
                      "p75", "p95", "p99", "max", "unit"]
    _write_csv(output_dir / "summary_statistics.csv", summary_rows, summary_fields)

    high_mag = force_magnitudes["high"]
    extreme_mask = np.asarray(
        [row["high_force_max_magnitude_eV_per_A"] > 1000 for row in frame_rows]
    )
    extreme_rows = [row for row, selected in zip(frame_rows, extreme_mask) if selected]
    extreme_rows.sort(key=lambda row: float(row["high_force_max_magnitude_eV_per_A"]), reverse=True)
    _write_csv(output_dir / "force_outlier_frames.csv", extreme_rows, frame_fields)
    ordinary_high_mag = np.concatenate([
        force_magnitudes["high"][sum(map(len, frames[:index])) : sum(map(len, frames[:index + 1]))]
        for index, selected in enumerate(extreme_mask) if not selected
    ])

    report = f"""# delta_labeled.extxyz analysis

- Structures: {len(frames):,}
- Atoms: {sum(map(len, frames)):,} ({len(frames[0])} per structure)
- Energy convention: `delta_energy = high_energy - low_energy`
- Maximum stored/computed energy-delta mismatch: {np.max(np.abs(stored_delta_e - delta_e)):.3e} eV
- Maximum stored/computed force-delta mismatch: {np.max(np.abs(stored_delta_f - delta_f)):.3e} eV/Å

## Main results

- Low-level energy: mean {low_e.mean():.6f} eV; standard deviation {low_e.std(ddof=1):.6f} eV; range {low_e.min():.6f} to {low_e.max():.6f} eV.
- High-level energy: mean {high_e.mean():.6f} eV; standard deviation {high_e.std(ddof=1):.6f} eV; range {high_e.min():.6f} to {high_e.max():.6f} eV.
- High − low energy: mean {delta_e.mean():.6f} eV; median {np.median(delta_e):.6f} eV; standard deviation {delta_e.std(ddof=1):.6f} eV; range {delta_e.min():.6f} to {delta_e.max():.6f} eV.
- Low/high energy Pearson correlation: {np.corrcoef(low_e, high_e)[0, 1]:.6f}.
- Low-level force magnitude: median {np.median(force_magnitudes['low']):.6f} eV/Å; p99 {_percentile(force_magnitudes['low'], 99):.6f} eV/Å; maximum {force_magnitudes['low'].max():.6f} eV/Å.
- High-level force magnitude: median {np.median(high_mag):.6f} eV/Å; p99 {_percentile(high_mag, 99):.6f} eV/Å; maximum {high_mag.max():.6f} eV/Å.
- High-level force magnitudes above 1,000 eV/Å: {np.count_nonzero(high_mag > 1000):,} atoms ({100 * np.mean(high_mag > 1000):.3f}%).
- Structures with maximum high-level force magnitude > 1,000 eV/Å: {len(extreme_rows)} ({100 * len(extreme_rows) / len(frames):.2f}%).
- After excluding those structures, the high-level force-magnitude median is {np.median(ordinary_high_mag):.6f} eV/Å, p99 is {_percentile(ordinary_high_mag, 99):.6f} eV/Å, and maximum is {ordinary_high_mag.max():.6f} eV/Å.

The exceptionally large high-level-force tail should be checked before training. See `force_outlier_frames.csv` for the affected structures, sorted from most to least extreme.
"""
    (output_dir / "analysis_report.md").write_text(report, encoding="utf-8")

    print(f"Analyzed {len(frames)} structures and {sum(map(len, frames))} atoms")
    print(f"Outputs written to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("delta_labeled.extxyz"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_delta_labeled"))
    args = parser.parse_args()
    analyze(args.input.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
