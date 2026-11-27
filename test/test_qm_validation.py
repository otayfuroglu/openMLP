import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.units import Hartree

from openmlp.qm_calc.qm_validation import deep_merge, validate_orca_result


def output(method_line="", cycles=12, gap=True):
    orbitals = """
ORBITAL ENERGIES
  NO   OCC          E(Eh)            E(eV)
  0    2.0000       -0.100000        -2.7211
  1    0.0000        0.100000         2.7211
""" if gap else ""
    return f"""
SCF CONVERGED AFTER {cycles} CYCLES
{orbitals}
{method_line}
FINAL SINGLE POINT ENERGY -10.000000000000
ORCA TERMINATED NORMALLY
TOTAL RUN TIME: 0 days 0 hours 2 minutes 30 seconds 0 msec
"""


def write_engrad(path, gradient=None):
    gradient = np.zeros((2, 3)) if gradient is None else np.asarray(gradient)
    values = [2, -10.0, *gradient.reshape(-1)]
    path.write_text("\n".join(str(value) for value in values), encoding="utf-8")


class ValidationTests(unittest.TestCase):
    def run_case(self, simple_input, calc_type, text, config, gradient=None):
        with tempfile.TemporaryDirectory() as tmp:
            previous = os.getcwd()
            os.chdir(tmp)
            try:
                Path("orca.out").write_text(text, encoding="utf-8")
                atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.7]])
                forces = None
                if calc_type == "engrad":
                    write_engrad(Path("orca.engrad"), gradient)
                    from ase.units import Bohr
                    forces = -np.asarray(gradient if gradient is not None else np.zeros((2, 3))) * Hartree / Bohr
                atoms.calc = SinglePointCalculator(atoms, energy=-10 * Hartree, forces=forces)
                return validate_orca_result(
                    atoms, calc_type=calc_type, simple_input=simple_input,
                    config=config, attempt_started_at=Path("orca.out").stat().st_mtime - 1,
                )
            finally:
                os.chdir(previous)

    def test_dft_energy_and_forces(self):
        result = self.run_case("ENGRAD PBE D4", "engrad", output(), {"enabled": True})
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.method_family, "scf")

    def test_mp2_method_and_gradient_markers(self):
        text = output("RI-MP2 CORRELATION ENERGY: -0.2 Eh\nThe final MP2 gradient")
        result = self.run_case("ENGRAD RI-MP2", "engrad", text, {"enabled": True})
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.method_family, "mp2")

    def test_ccsd_energy_only_does_not_require_gradient(self):
        result = self.run_case(
            "DLPNO-CCSD(T1)", "energy", output("E(CCSD(T)) -10.0"),
            {"enabled": True, "required_properties": ["energy"]},
        )
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.required_properties, "energy")

    def test_warning_can_quarantine(self):
        result = self.run_case(
            "ENGRAD PBE", "engrad", output(cycles=120),
            {"enabled": True, "warnings": {"max_abs_force_ev_per_angstrom": 1.0}},
            gradient=np.full((2, 3), 0.1),
        )
        self.assertEqual(result.status, "quarantined")

    def test_gap_threshold_zero_null_and_boundaries(self):
        for limit, gap, expected in [
            (0.0, -0.5321, "quarantined"),
            ("0.0", -0.5321, "quarantined"),
            (0.0, 0.0, "accepted"),
            (0.0, 0.1, "accepted"),
            (None, -0.5321, "accepted"),
            (0.2, 0.1, "quarantined"),
            (0.2, 0.2, "accepted"),
            (-0.05, -0.06, "quarantined"),
            (-0.05, -0.04, "accepted"),
        ]:
            with self.subTest(limit=limit, gap=gap):
                text = output().replace("-2.7211", "0.0000").replace("2.7211", str(gap))
                result = self.run_case(
                    "ENGRAD PBE", "engrad", text,
                    {"enabled": True, "warnings": {"min_homo_lumo_gap_ev": limit}},
                )
                self.assertEqual(result.status, expected)
                self.assertAlmostEqual(result.homo_lumo_gap_ev, gap)

    def test_omitted_gap_threshold_remains_disabled(self):
        text = output().replace("-2.7211", "0.0000").replace("2.7211", "-0.5321")
        result = self.run_case("ENGRAD PBE", "engrad", text, {"enabled": True})
        self.assertEqual(result.status, "accepted")

    def test_high_level_override_is_deep_merged(self):
        base = {
            "enabled": True,
            "hard_checks": {"normal_termination": True, "finite_energy": True},
            "warnings": {"max_abs_force_ev_per_angstrom": 100, "min_homo_lumo_gap_ev": 0.2},
        }
        override = {"warnings": {"max_abs_force_ev_per_angstrom": 200}}
        merged = deep_merge(base, override)
        self.assertEqual(merged["warnings"]["max_abs_force_ev_per_angstrom"], 200)
        self.assertEqual(merged["warnings"]["min_homo_lumo_gap_ev"], 0.2)
        self.assertTrue(merged["hard_checks"]["finite_energy"])


if __name__ == "__main__":
    unittest.main()
