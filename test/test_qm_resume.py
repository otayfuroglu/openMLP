import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ase import Atoms
from ase.io import write, read
from openmlp.qm_resume import prepare_qm_resume, inspect_qm_resume, guarded_qm
from openmlp import cycles, yaml_runner


def frame(label):
    atoms = Atoms('H', positions=[[0, 0, 0]])
    atoms.info['label'] = label
    return atoms


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'input.extxyz'
        self.output = self.root / 'engrad_input.extxyz'
        write(self.source, [frame('a'), frame('b'), frame('c')])

    def test_stale_claims_retry_but_quarantine_is_preserved(self):
        write(self.output, [frame('a')])
        quarantine = self.root / 'quarantine_engrad_input.extxyz'
        write(quarantine, [frame('b')])
        old = quarantine.read_bytes()
        self.output.with_suffix('.csv').write_text('FileNames\na\nb\nc\n')
        marker = self.root / 'qm_job_001.ok'
        marker.touch()
        result = prepare_qm_resume(self.root, self.source, self.output)
        self.assertEqual(result['missing_labels'], ['c'])
        self.assertEqual(result['success_fraction'], 1/3)
        self.assertEqual(quarantine.read_bytes(), old)
        self.assertFalse(marker.exists())
        self.assertTrue(self.root.joinpath('engrad_input.csv.before_resume').exists())
        with self.output.with_suffix('.csv').open() as handle:
            self.assertEqual(list(csv.reader(handle)), [['FileNames'], ['a'], ['b']])

    def test_preflight_missing_gbw_retries_without_duplicate_frame(self):
        write(self.output, [frame('a'), frame('b')])
        run = self.root / 'run_engrad_input'
        run.mkdir()
        (run / 'initial_a.gbw').write_bytes(b'gbw')
        state = prepare_qm_resume(self.root, self.source, self.output, require_gbw=True)
        self.assertEqual(state['completed_labels'], ['a'])
        self.assertEqual(state['missing_labels'], ['b', 'c'])
        self.assertEqual([a.info['label'] for a in read(self.output, index=':')], ['a'])
        self.assertTrue(self.output.with_name(self.output.name + '.before_resume').exists())

    def test_active_slurm_prevents_any_bookkeeping_change(self):
        csv_path = self.output.with_suffix('.csv')
        csv_path.write_text('FileNames\na\nb\nc\n')
        @guarded_qm
        def launch(qm_workdir):
            return prepare_qm_resume(qm_workdir, self.source, self.output)
        with patch('openmlp.qm_resume.shutil.which', return_value='/bin/squeue'), patch(
            'openmlp.qm_resume.subprocess.run', return_value=SimpleNamespace(
                returncode=0, stdout=f'999999|{self.root}\n', stderr='')):
            with self.assertRaisesRegex(RuntimeError, 'still active'):
                launch(self.root)
        self.assertEqual(csv_path.read_text(), 'FileNames\na\nb\nc\n')

    def test_changed_geometry_is_not_reused(self):
        atoms = frame('a')
        atoms.positions[0, 0] = 0.5
        write(self.output, [atoms])
        with self.assertRaisesRegex(ValueError, 'geometry changed'):
            inspect_qm_resume(self.source, self.output)

    def test_high_level_inspection_is_read_only(self):
        self.output.with_suffix('.csv').write_text('FileNames\na\nb\nc\n')
        state = yaml_runner._prepare_qm_resume_from_extxyz(self.root, self.source, self.output)
        self.assertEqual(state['missing_count'], 3)
        self.assertEqual(self.output.with_suffix('.csv').read_text(), 'FileNames\na\nb\nc\n')

    def test_completed_slurm_stage_skips_submission(self):
        write(self.output, [frame('a'), frame('b'), frame('c')])
        with patch('openmlp.qm_resume._check_active_jobs'), patch.object(cycles, '_submit_sbatch') as submit:
            result = cycles._run_qm_slurm(
                qm_input_extxyz=self.source, qm_workdir=self.root,
                qm_template=self.root/'unused.sh', qm_submit_jobs=1,
                qm_calc_type='engrad', qm_calculator_type='orca',
                qm_executable_path='orca', qm_simple_input='ENGRAD PBE',
                qm_python_path='python', qm_n_core=8, qm_nprocs=8,
                qm_maxcore=1000, qm_calculate_charges=False, poll_seconds=1,
                qm_initial_gbw_source_dirs=[])
        submit.assert_not_called()
        self.assertEqual(result[0], self.output)

    def test_quarantine_does_not_satisfy_acceptance_threshold(self):
        write(self.output, [frame('a')])
        write(self.root/'quarantine_engrad_input.extxyz', [frame('b'), frame('c')])
        with patch('openmlp.qm_resume._check_active_jobs'), patch.object(cycles, '_submit_sbatch') as submit:
            with self.assertRaisesRegex(RuntimeError, 'accepted fraction'):
                cycles._run_qm_slurm(
                    qm_input_extxyz=self.source, qm_workdir=self.root,
                    qm_template=self.root/'unused.sh', qm_submit_jobs=1,
                    qm_calc_type='engrad', qm_calculator_type='orca',
                    qm_executable_path='orca', qm_simple_input='ENGRAD PBE',
                    qm_python_path='python', qm_n_core=8, qm_nprocs=8,
                    qm_maxcore=1000, qm_calculate_charges=False, poll_seconds=1,
                    qm_initial_gbw_source_dirs=[])
        submit.assert_not_called()
