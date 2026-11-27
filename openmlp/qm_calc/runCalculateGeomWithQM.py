
import os, sys
sys.path.insert(0, "/path/to/deepMOF_dev")
from calculateGeomWithQM import CaculateData
import multiprocessing
#  import getpass
import argparse
import json
from pathlib import Path
from ase.io import read


#  USER = getpass.getuser()

parser = argparse.ArgumentParser(description="Give something ...")
parser.add_argument("-in_extxyz", type=str, required=True)
parser.add_argument("-qm_executable_path", type=str, required=True)
parser.add_argument("-calc_type", type=str, required=True)
parser.add_argument("-calculator_type", type=str, required=True)
parser.add_argument("-n_core", type=int, required=True)
parser.add_argument(
    "-qm_nprocs",
    dest="qm_nprocs",
    type=int,
    default=None,
    help="QM backend nprocs value. Default: n_core.",
)
parser.add_argument(
    "-qm_maxcore",
    dest="qm_maxcore",
    type=int,
    default=2200,
    help="QM backend maxcore value in MB per core.",
)
parser.add_argument(
    "-qm_simple_input",
    dest="qm_simple_input",
    type=str,
    default="",
    help="Optional QM simple input line. If omitted, the OpenMLP default is used.",
)
parser.add_argument(
    "-calculate_charges",
    type=int,
    default=1,
    help="Set to 1 to read/write extra charge arrays, 0 to skip charge calculation/parsing.",
)
parser.add_argument(
    "--keep-out-dir",
    action="store_true",
    help="Keep per-structure QM output directories after calculation.",
)
parser.add_argument(
    "--qm-scratch-root",
    default="",
    help=(
        "Node-local directory for temporary QM files. With --keep-out-dir, a normally "
        "completed calculation copies back every remaining file except names containing "
        "'tmp' or 'bas'; a failed calculation copies back only diagnostic files."
    ),
)
parser.add_argument("-qm_workers_per_job", type=int, default=0)
parser.add_argument("-qm_validation_json", default="{}")
parser.add_argument("-qm_outputs_json", default="{}")
parser.add_argument("-qm_scratch_json", default="{}")
args = parser.parse_args()


cwd = os.getcwd()

n_core = args.n_core
qm_executable_path = args.qm_executable_path
calc_type = args.calc_type
calculator_type = args.calculator_type
qm_nprocs = int(args.qm_nprocs) if args.qm_nprocs is not None else int(n_core)
if qm_nprocs < 1:
    raise ValueError("-qm_nprocs must be >= 1")
qm_maxcore = int(args.qm_maxcore)
calculate_charges = bool(int(args.calculate_charges))

in_extxyz = args.in_extxyz
in_extxyz = in_extxyz.split('/')[-1]
in_extxyz_path = f"{cwd}/{in_extxyz}"
#  out_extxyz = "/".join(in_extxyz[0:-1]) + "/sp_" + in_extxyz[-1]
out_extxyz_path = f"{cwd}/{calc_type}_{in_extxyz}"
#  csv_path = in_extxyz.replace(".extxyz", ".csv")
csv_path = f"{cwd}/{calc_type}_{in_extxyz.replace('.extxyz', '.csv')}"
#  OUT_DIR = "run_" + in_extxyz[-1].split(".")[0]
#  os.chdir(os.getcwd())

# set default
n_task = 8

atoms_list = read(in_extxyz_path, index=":")
if calculator_type == "g16":
    n_task = 1
elif len(atoms_list) == 1:
    n_task = n_core
else:
    if n_core == 20:
        n_task = 10
    if n_core == 24 or n_core == 48:
        n_task = 6
    if n_core == 40 or n_core == 80:
        n_task = 8
    if n_core == 28 or n_core == 56:
        n_task = 4
    if n_core == 112:
        #  n_task = 16
        n_task = 16
    if n_core == 110:
        n_task = 10
        #  n_task = 22
        #  n_task = 54

n_task = qm_nprocs

n_proc = int(args.qm_workers_per_job) if args.qm_workers_per_job > 0 else int(n_core / n_task)
if n_proc < 1:
    n_proc = 1
if n_proc * n_task > n_core:
    raise ValueError(
        f"workers_per_job ({n_proc}) * qm_nprocs ({n_task}) exceeds n_core ({n_core})"
    )

properties = ["energy", "forces", "dipole_moment"]

validation_config = json.loads(args.qm_validation_json or "{}")
outputs_config = json.loads(args.qm_outputs_json or "{}")
scratch_config = json.loads(args.qm_scratch_json or "{}")
scratch_root = args.qm_scratch_root.strip()
scratch_mode = str(scratch_config.get("mode", "off")).lower()
if not scratch_root and scratch_mode == "path":
    scratch_root = str(scratch_config.get("path", "") or "").strip()
if not scratch_root and scratch_mode == "slurm_tmp":
    fallback = str(scratch_config.get("fallback_root", "/tmp"))
    scratch_root = os.environ.get("SLURM_TMPDIR", "") or str(
        Path(fallback) / f"openmlp_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    )

#  Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
#  os.chdir(OUT_DIR)

calculate = CaculateData(qm_executable_path, calc_type, calculator_type,
                         n_task, in_extxyz_path, out_extxyz_path,
                         csv_path, rm_out_dir=not args.keep_out_dir,
                         qm_simple_input=args.qm_simple_input,
                         qm_maxcore=qm_maxcore,
                         calculate_charges=calculate_charges,
                         scratch_root=scratch_root or None,
                         validation_config=validation_config,
                         retained_orca_files=outputs_config.get("failed_keep_files"),
                         completed_exclude_patterns=outputs_config.get("completed_exclude_patterns"))
print(f"QM resources: nprocs={n_task}, maxcore={qm_maxcore}, workers={n_proc}")
print(f"Extra charge calculation: {'on' if calculate_charges else 'off'}")
print(
    f"QM scratch: {scratch_root if scratch_root else 'shared working directory'}"
)
print ("Nuber of out of range geomtries", calculate.countAtoms())
print("QM calculations Running...")
# set remove file if has error
#  calculate.rmNotConvFiles()
calculate.calculate_data(n_proc)
print("DONE")
#  print("All process taken %2f minutes" %((time.time()- start) / 60.0))
