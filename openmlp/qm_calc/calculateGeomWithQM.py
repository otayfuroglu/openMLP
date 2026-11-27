#
from ase.io import read, write
import fcntl
import fnmatch
import json
import os, shutil
import time
#  from dftd4 import D4_model
from ase.calculators.gaussian import Gaussian

from ase.calculators.orca import ORCA
from ase.calculators.orca import OrcaProfile
#from gpaw import GPAW, PW

#  import numpy as np
import pandas as pd
import multiprocessing

from pathlib import Path
try:
    from .orca_io import (read_orca_h_charges,
                          read_orca_chelpg_charges,
                          read_orca_ddec_charges)
    from .gaussian_io import read_esp_charges
except ImportError:
    from orca_io import (read_orca_h_charges,
                         read_orca_chelpg_charges,
                         read_orca_ddec_charges)
    from gaussian_io import read_esp_charges
try:
    from .qm_validation import (
        ValidationResult, detect_method_family, normalize_validation_config,
        validate_orca_result,
    )
except ImportError:
    from qm_validation import (
        ValidationResult, detect_method_family, normalize_validation_config,
        validate_orca_result,
    )


def _append_error(error_path, message):
    with open(error_path, "a", encoding="utf-8", errors="replace") as handle:
        handle.write(str(message).rstrip() + "\n")


def _validate_orca_success(atoms, label="orca"):
    out_path = Path(f"{label}.out")
    if not out_path.exists():
        raise RuntimeError(f"Missing ORCA output file: {out_path}")

    out_text = out_path.read_text(encoding="utf-8", errors="replace")
    if "ORCA TERMINATED NORMALLY" not in out_text:
        raise RuntimeError(
            f"ORCA did not terminate normally for {label}; refusing to write this structure."
        )
    if "ORCA finished by error termination" in out_text:
        raise RuntimeError(
            f"ORCA error termination detected for {label}; refusing to write this structure."
        )

    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    if forces.shape != (len(atoms), 3):
        raise RuntimeError(
            f"Invalid ORCA forces shape for {label}: {forces.shape}; expected {(len(atoms), 3)}."
        )
    return energy, forces



def prepareDDECinput(base):
    input_txt = f"""
        <periodicity along A, B, and C vectors>
        .false.
        .false.
        .false.
        </periodicity along A, B, and C vectors>

        <atomic densities directory complete path>
        {str(Path.home())}/miniconda3/pkgs/chargemol-3.5-h1990efc_0/share/chargemol/atomic_densities/
        </atomic densities directory complete path>

        <input filename>
        {base}.wfx
        </input filename>

        <charge type>
        DDEC6
        </charge type>

        <compute BOs>
        .false.
        </compute BOs>
    """
    with open("job_control.txt", "w") as fl:
        print(input_txt, file=fl)


def orca_calculator(
    qm_executable_path,
    base,
    calc_type,
    n_task,
    initial_gbw=['', ''],
    qm_simple_input=None,
    qm_maxcore=2200,
):
    if qm_simple_input is None or not str(qm_simple_input).strip():
        qm_simple_input = (
            f"{calc_type.upper()} "
            "PBE D4 DEF2-TZVP DEF2/J RIJDX MINIPRINT NOPRINTMOS NoKeepInts NOKEEPDENS CHELPG AIM"
        )
    calc = ORCA(
        profile=OrcaProfile(qm_executable_path),
        # label=label,
        charge=0, mult=1,
        orcasimpleinput=f"{qm_simple_input} {initial_gbw[0]}".strip(),
        orcablocks= '%scf Convergence tight \n maxiter 250 \n AutoTRAHIter 70 end \n %output \n' \
            + ' Print[ P_Hirshfeld] 1 end \n %maxcore ' + str(int(qm_maxcore)) + ' \n %pal nprocs ' \
            + str(n_task) + ' end' \
            + initial_gbw[1]
    )
    return calc


def g16Calculator(label, n_task):

     calc = Gaussian(
         label=label,
         chk=f"{label}.chk",
         save=None,
         nprocshared=n_task,
         xc="wb97xd",
         basis="6-311++G(3df,3pd)",
         scf="maxcycle=100",
         pop="MK, Hirshfeld",
         #  extra="# Force",
         extra="# Force SCRF=(SMD, solvent=water)",
         addsec=None,
     )

     return calc


class CaculateData():
    def __init__(self, qm_executable_path, calc_type, calculator_type, n_task,
                 in_extxyz_path, out_extxyz_path, csv_path,
                 base_dir=None, rm_out_dir=True,
                 qm_simple_input=None,
                 qm_maxcore=2200,
                 calculate_charges=True,
                 scratch_root=None,
                 retained_orca_files=None,
                 validation_config=None,
                 completed_exclude_patterns=None,
                ):

        self.qm_executable_path = qm_executable_path
        self.qm_simple_input = qm_simple_input
        self.qm_maxcore = int(qm_maxcore)
        self.calculate_charges = bool(calculate_charges)
        self.scratch_root = Path(scratch_root).resolve() if scratch_root else None
        self.retained_orca_files = tuple(
            ("orca.out", "orca.err", "orca.inp", "orca.engrad")
            if retained_orca_files is None else retained_orca_files
        )
        self.validation_config = normalize_validation_config(validation_config, calc_type)
        self.completed_exclude_patterns = tuple(
            ("*tmp*", "*bas*")
            if completed_exclude_patterns is None else completed_exclude_patterns
        )
        if self.validation_config.get("enabled", False) and calculator_type.lower() != "orca":
            raise NotImplementedError(
                f"QM validation backend is not implemented for {calculator_type!r}; "
                "disable validation or add a backend adapter."
            )
        self.in_extxyz_path = in_extxyz_path
        self.out_extxyz_path = out_extxyz_path
        self.csv_path = csv_path

        self.BASE_DIR = base_dir
        if self.BASE_DIR is None:
            self._setBASE_DIR()
        self.rm_out_dir = rm_out_dir

        self.atoms_list = None
        self._loadAtaoms()

        self.calc_type = calc_type
        self.calculator_type = calculator_type
        self.n_task = n_task

        self._checkCSVFile()

        self.rm_files = False

    def _append_atoms(self, path, atoms):
        lock_path = Path(str(path) + ".lock")
        with open(lock_path, "w") as lock_handle:
            fcntl.flock(lock_handle, fcntl.LOCK_EX)
            try:
                write(path, atoms, append=True)
            finally:
                fcntl.flock(lock_handle, fcntl.LOCK_UN)

    def _append_validation_report(self, label, result):
        path = Path(self.BASE_DIR) / f"qm_validation_{Path(self.in_extxyz_path).stem}.csv"
        lock_path = Path(str(path) + ".lock")
        with open(lock_path, "w") as lock_handle:
            fcntl.flock(lock_handle, fcntl.LOCK_EX)
            try:
                pd.DataFrame([{"label": label, **result.as_dict()}]).to_csv(
                    path, mode="a", header=not path.exists(), index=False
                )
            finally:
                fcntl.flock(lock_handle, fcntl.LOCK_UN)

    def _archive_orca_outputs(self, source_dir, archive_dir, completed_normally=False):
        """Copy completed ORCA files, excluding temporary/basis intermediates."""
        archive_dir.mkdir(parents=True, exist_ok=True)
        if completed_normally:
            sources = [
                path for path in Path(source_dir).iterdir()
                if path.is_file()
                and not any(
                    fnmatch.fnmatch(path.name.lower(), pattern.lower())
                    for pattern in self.completed_exclude_patterns
                )
            ]
        else:
            sources = [Path(source_dir) / filename for filename in self.retained_orca_files]
        for source in sources:
            if source.exists() and source.is_file():
                shutil.copy2(source, Path(archive_dir) / source.name)

    def _finish_calculation_dir(self, out_dir, archive_dir, completed_normally=False):
        if self.scratch_root is not None:
            if not self.rm_out_dir:
                self._archive_orca_outputs(
                    out_dir, archive_dir, completed_normally=completed_normally
                )
            shutil.rmtree(out_dir, ignore_errors=True)
        elif self.rm_out_dir:
            shutil.rmtree(out_dir, ignore_errors=True)

    def _setBASE_DIR(self):
        self.BASE_DIR = os.getcwd()

    def _goBASE_DIR(self):
        os.chdir(self.BASE_DIR)

    def _loadAtaoms(self):
        self.atoms_list = read(self.in_extxyz_path, index=":")

    def _setOrcaParser(self):
        self.fromOrcaParser = True

    def rmNotConvFiles(self):
        self.rm_files = True

    def _checkCSVFile(self):
        if not os.path.exists(self.csv_path):
            df = pd.DataFrame(columns=["FileNames"])
            df.to_csv(self.csv_path, index=None)

    def _add_calculated_file(self, df_calculated_files, label):
        df_calculated_files_new = pd.DataFrame([label], columns=["FileNames"])
        df_calculated_files_new.to_csv(self.csv_path, mode='a', header=False, index=None)

    def _claim_calculated_file(self, label):
        lock_path = f"{self.csv_path}.lock"
        with open(lock_path, "w") as lock_handle:
            fcntl.flock(lock_handle, fcntl.LOCK_EX)
            try:
                self._checkCSVFile()
                df_calculated_files = pd.read_csv(self.csv_path, index_col=None)
                calculated_files = df_calculated_files["FileNames"].to_list()
                if label in calculated_files:
                    return False
                self._add_calculated_file(df_calculated_files, label)
                return True
            finally:
                fcntl.flock(lock_handle, fcntl.LOCK_UN)

    def _readSetOrcaCharges(self, atoms, label="orca"):
        # get hirshfeld point chargess externally
        h_charges = read_orca_h_charges(f"{label}.out")
        atoms.arrays["HFPQ"] = h_charges

        chelpg_charges = read_orca_chelpg_charges(f"{label}.pc_chelpg")
        atoms.arrays["CHELPGPQ"] = chelpg_charges

        prepareDDECinput(label)
        # to produce wfn and wfx file for charhemol by orca_2aim
        os.system(f"{self.qm_executable_path}_2aim {label}")
        os.system(f"{str(Path.home())}/miniconda3/pkgs/chargemol-3.5-h1990efc_0/bin/chargemol")

        ddec_charges = read_orca_ddec_charges("DDEC6_even_tempered_net_atomic_charges.xyz")
        atoms.arrays["DDECPQ"] = ddec_charges

    def _readSetG16Charges(self, atoms, label):
        # get M-K ESP point chargess externally
        esp_charges = read_esp_charges(f"{label}.log")
        atoms.arrays["MK_ESPQ"] = esp_charges

    def _calculate_data(self, idx):

        # to prevent nested out dir for same time proccessors
        self._goBASE_DIR()

        atoms = self.atoms_list[idx]
        #  try:
        label = atoms.info["label"]
        #  except:
        #      label = "frame_" + "{0:0>5}".format(idx)
        #      atoms.info["label"] = label


        if not self._claim_calculated_file(label):
            print("The %s file have already calculated\n" %label)
            #  self.i += 1
            return None

        #  label = "orca_%s" %label

        run_name = f"run_{self.calc_type}_" + Path(self.in_extxyz_path).stem
        GBW_DIR = Path(self.BASE_DIR) / run_name
        GBW_DIR.mkdir(parents=True, exist_ok=True)
        ARCHIVE_DIR = GBW_DIR / label
        if self.scratch_root is None:
            OUT_DIR = ARCHIVE_DIR
        else:
            OUT_DIR = self.scratch_root / run_name / label
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        if self.calculator_type.lower() == "orca":
            # NOTE
            initial_gbw_name = "initial_" + label.split("_")[0] + ".gbw"
            #  initial_gbw_name = "initial_" + "_".join(label.split("_")[:5]) + ".gbw"
        #  initial_gbw_file = [flname for flname in os.listdir(GBW_DIR) if ".gbw" in flname]
            initial_gbw_file = os.path.exists(GBW_DIR/Path(initial_gbw_name))

        os.chdir(OUT_DIR)
        print(f"working in {OUT_DIR} directory\n")

        try:
            attempt_started_at = time.time()
            validation = None
            if self.calculator_type.lower() == "orca":
                if initial_gbw_file:
                    shutil.copy2(f"{GBW_DIR}/{initial_gbw_name}", OUT_DIR)
                    initial_gbw = ['MORead',  '\n%moinp "{}"'.format(initial_gbw_name)]
                    atoms.set_calculator(orca_calculator(self.qm_executable_path, label,
                                                         self.calc_type, self.n_task, initial_gbw,
                                                         self.qm_simple_input,
                                                         self.qm_maxcore))
                else:
                    atoms.set_calculator(orca_calculator(self.qm_executable_path, label,
                                                         self.calc_type, self.n_task,
                                                         qm_simple_input=self.qm_simple_input,
                                                         qm_maxcore=self.qm_maxcore))
            elif self.calculator_type.lower() == "g16":
                atoms.set_calculator(g16Calculator(label, self.n_task))

            # orca calculation start
            atoms.get_potential_energy()
            if self.calculator_type.lower() == "orca":
                if self.validation_config.get("enabled", False):
                    validation = validate_orca_result(
                        atoms, calc_type=self.calc_type,
                        simple_input=self.qm_simple_input or "",
                        config=self.validation_config, label="orca",
                        attempt_started_at=attempt_started_at,
                    )
                    self._append_validation_report(label, validation)
                    if validation.status == "rejected":
                        raise RuntimeError(f"QM validation rejected: {validation.reasons}")
                else:
                    _validate_orca_success(atoms, label="orca")
                if self.calculate_charges:
                    self._readSetOrcaCharges(atoms, label="orca")
            elif self.calculator_type == "g16":
                if self.calculate_charges:
                    self._readSetG16Charges(atoms, label)

            #  if self.i == 1:
            if self.calculator_type.lower() == "orca":
                if not initial_gbw_file:
                    shutil.move("orca.gbw", f"{GBW_DIR}/{initial_gbw_name}")

            #  os.system("rm %s*" %label)
            destination = self.BASE_DIR/Path(self.out_extxyz_path)
            if validation is not None and validation.status == "quarantined":
                destination = destination.with_name("quarantine_" + destination.name)
            self._append_atoms(destination, atoms)
            self._finish_calculation_dir(
                OUT_DIR, ARCHIVE_DIR, completed_normally=True
            )
            os.chdir(self.BASE_DIR)
        except Exception as exc:
            print("Error for %s: %s" %(label, exc))
            _append_error("orca.err", f"OpenMLP structure failure for {label}: {exc}")
            if self.validation_config.get("enabled", False) and validation is None:
                required = self.validation_config.get("required_properties", [])
                failure = ValidationResult(
                    status="rejected",
                    reasons=f"calculation/process failure: {exc}",
                    backend=self.calculator_type.lower(),
                    method_family=detect_method_family(self.qm_simple_input or ""),
                    required_properties=",".join(required),
                )
                self._append_validation_report(label, failure)

            # remove this non SCF converged file from xyz directory.
            if self.rm_files:
                os.remove("%s/%s" %(self.filesDIR, file_name))
                #  print(file_name, "Removed!")

            # remove all orca temp out files related to label from runGeom directory.
            #  os.system("rm %s/%s*" %(OUT_DIR, label))
            self._finish_calculation_dir(OUT_DIR, ARCHIVE_DIR)
            os.chdir(self.BASE_DIR)
        #      return None

    def countAtoms(self):
        return len(self.atoms_list)

    def calculate_data(self, n_proc):

        #  self.i = 0
        from random import shuffle
        idxs = [i for i in range(self.countAtoms())]
        shuffle(idxs)
        with multiprocessing.Pool(n_proc) as pool:
            pool.map(self._calculate_data, idxs)
        pool.close()
