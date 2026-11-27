import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from openmlp import cycles


class PreflightValidationTests(unittest.TestCase):
    def test_preflight_disables_validation_without_mutating_main_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root / "submit.sh"
            template.touch()
            source = root / "input.extxyz"
            validation = json.dumps({
                "enabled": True,
                "warnings": {"min_homo_lumo_gap_ev": 0.0},
            })
            args = SimpleNamespace(
                qm_slurm_template=str(template), qm_submit_jobs=1,
                qm_calc_type="engrad", qm_calculator_type="orca",
                qm_executable_path="orca", qm_simple_input="ENGRAD PBE",
                qm_n_core=8, qm_nprocs=8, qm_maxcore=1000,
                skip_qm_charges=True, slurm_poll_seconds=1,
                qm_workers_per_job=1, qm_validation_json=validation,
                qm_scratch_json="{}", qm_outputs_json="{}",
            )
            with patch.object(cycles, "_prepare_preflight_input", return_value=(source, ["sample"])), patch.object(
                cycles, "_update_preflight_report", return_value={"sample": "success"}
            ), patch.object(
                cycles, "_run_qm_slurm", return_value=(root / "engrad_input.extxyz", None)
            ) as submit:
                cycles._run_qm_preflight_slurm(source, root, args, "python")
            self.assertEqual(
                json.loads(submit.call_args.kwargs["qm_validation_json"]),
                {"enabled": False},
            )
            self.assertEqual(args.qm_validation_json, validation)
            self.assertTrue(submit.call_args.kwargs["require_gbw"])


if __name__ == "__main__":
    unittest.main()
