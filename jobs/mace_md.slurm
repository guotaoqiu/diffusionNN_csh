#!/bin/bash
#SBATCH --job-name=mace_md
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out
#
# Molecular dynamics with a MACE model on one GPU. Set the #SBATCH lines for your cluster, then submit
# from the top folder of the repository:
#
#   XYZ=start.extxyz OUT=runs/md300 STEPS=20000 TEMP=300 sbatch jobs/mace_md.slurm
#   XYZ=start.extxyz OUT=runs/anneal SCHEDULE="300:4000 1500:40000 300:20000" sbatch jobs/mace_md.slurm
#
# The run stops by itself after SECONDS_MAX and leaves OUT/restart.npz. Submitted again with the same
# settings it goes on from there.
#
# XYZ          start structure (a file that ASE reads)
# OUT          folder of the run
# STEPS, TEMP  one run of STEPS steps in all at TEMP (K); or
# SCHEDULE     a list of TEMPERATURE:STEPS, see mace/anneal_md.sh
# MD_OPTS      options of mace/mace_md.py; the default is MACE-MH-1 with the omat_pbe head and D3, in
#              single precision with the cuEquivariance kernels
# SECONDS_MAX  this job ends after this time (20000; keep it below the time limit above)
# PYTHON       the Python of the environment with mace-torch (python)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# source /path/to/your/mace/environment/bin/activate

XYZ=${XYZ:?give XYZ=the start structure}
OUT=${OUT:?give OUT=the folder of the run}
MD_OPTS=${MD_OPTS:---model mh-1 --head omat_pbe --dtype float32 --cueq}
MD_OPTS="$MD_OPTS --max-seconds ${SECONDS_MAX:-20000}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

if [ -n "${SCHEDULE:-}" ]; then
  XYZ="$XYZ" OUT="$OUT" SCHEDULE="$SCHEDULE" MD_OPTS="$MD_OPTS" PYTHON="${PYTHON:-python}" bash mace/anneal_md.sh
else
  # shellcheck disable=SC2086
  "${PYTHON:-python}" mace/mace_md.py run --xyz "$XYZ" --out "$OUT" --steps "${STEPS:?give STEPS or SCHEDULE}" --temp "${TEMP:-300}" $MD_OPTS
fi
"${PYTHON:-python}" mace/mace_md.py analyse --run "$OUT" --cells ${CELLS:-1 1}
