#!/bin/bash
#SBATCH --job-name=mace_ft
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#
# Fine-tuning of a MACE foundation model on one GPU (mace/finetune_mace.sh), or a training from scratch
# with SCRIPT=mace/train_mace.sh. Set the #SBATCH lines for your cluster, then submit from the top folder
# of the repository, with the settings of the script as environment variables:
#
#   TRAIN=data/train.xyz VALID=data/valid.xyz TEST=data/test.xyz OUT=runs/mace_ft sbatch jobs/mace_finetune.slurm
#
# Submitted again with the same settings it goes on from the last checkpoint in OUT.
# Not run by us yet (see the README); memory and time above are a first guess.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# source /path/to/your/mace/environment/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
bash "${SCRIPT:-mace/finetune_mace.sh}"
