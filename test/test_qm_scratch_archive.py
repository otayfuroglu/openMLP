from pathlib import Path
import tempfile
import unittest

from openmlp.qm_calc.calculateGeomWithQM import CaculateData


class QmScratchArchiveTests(unittest.TestCase):
    def test_completed_run_keeps_non_temporary_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scratch = root / "scratch" / "frame"
            archive = root / "shared" / "frame"
            scratch.mkdir(parents=True)
            for filename in ("orca.out", "orca.err", "orca.inp", "orca.engrad"):
                (scratch / filename).write_text(filename, encoding="utf-8")
            (scratch / "orca.PAUX.tmp").write_bytes(b"large temporary data")
            (scratch / "orca.bas0").write_bytes(b"basis intermediate")
            (scratch / "orca.gbw").write_bytes(b"wavefunction")
            (scratch / "orca.property.txt").write_text("properties", encoding="utf-8")
            (scratch / "trajectory.xyz").write_text("xyz", encoding="utf-8")

            calculator = CaculateData.__new__(CaculateData)
            calculator.scratch_root = root / "scratch"
            calculator.rm_out_dir = False
            calculator.retained_orca_files = (
                "orca.out", "orca.err", "orca.inp", "orca.engrad"
            )
            calculator.completed_exclude_patterns = ("*tmp*", "*bas*")
            calculator._finish_calculation_dir(
                scratch, archive, completed_normally=True
            )

            self.assertFalse(scratch.exists())
            self.assertEqual(
                sorted(path.name for path in archive.iterdir()),
                [
                    "orca.engrad", "orca.err", "orca.gbw", "orca.inp",
                    "orca.out", "orca.property.txt", "trajectory.xyz",
                ],
            )

    def test_failed_run_keeps_only_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scratch = root / "scratch" / "frame"
            archive = root / "shared" / "frame"
            scratch.mkdir(parents=True)
            for filename in ("orca.out", "orca.err", "orca.inp", "orca.engrad"):
                (scratch / filename).write_text(filename, encoding="utf-8")
            (scratch / "orca.gbw").write_bytes(b"incomplete wavefunction")

            calculator = CaculateData.__new__(CaculateData)
            calculator.scratch_root = root / "scratch"
            calculator.rm_out_dir = False
            calculator.retained_orca_files = (
                "orca.out", "orca.err", "orca.inp", "orca.engrad"
            )
            calculator.completed_exclude_patterns = ("*tmp*", "*bas*")
            calculator._finish_calculation_dir(
                scratch, archive, completed_normally=False
            )

            self.assertEqual(
                sorted(path.name for path in archive.iterdir()),
                ["orca.engrad", "orca.err", "orca.inp", "orca.out"],
            )


if __name__ == "__main__":
    unittest.main()
