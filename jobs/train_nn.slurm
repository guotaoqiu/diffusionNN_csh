#!/bin/bash
#SBATCH --job-name=nn_train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH --output=%x_%j.out
#
# Training of the denoiser on one GPU. Set the #SBATCH lines for your cluster, then submit from the top
# folder of the repository:
#
#   FRAMES=data/relaxed_frames.npz RUN=runs/base sbatch jobs/train_nn.slurm
#   FRAMES=data/relaxed_frames.npz RUN=runs/kept EXTRA="--keep-layer --keep-sigma 0.1 --layer-rule 2 1 4" sbatch jobs/train_nn.slurm
#
# The job stops by itself after MINUTES and leaves RUN/model.pt. Submitted again with the same settings it
# goes on from there (--resume), so a long training is a chain of the same job. The settings below are the
# ones of our trainings; 100,000 steps took about 2.4 h on one RTX 4090.
#
# FRAMES   the structures, a file written by "train_denoiser.py --save-frames"
# RUN      folder of the training
# STEPS    steps of the whole training (100000)
# MINUTES  this job ends after this time (270; keep it below the time limit above)
# EXTRA    more options of tools/train_denoiser.py
# DEVICE   cuda (default) or cpu
# PYTHON   the Python of the environment with torch and e3nn (python)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# source /path/to/your/environment/bin/activate

FRAMES=${FRAMES:?give FRAMES=the file with the structures}
RUN=${RUN:?give RUN=the folder of the training}
NT=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT

# shellcheck disable=SC2086
"${PYTHON:-python}" tools/train_denoiser.py --frames "$FRAMES" --out "$RUN" --resume \
  --seed "${SEED:-1}" --hidden "48x0e + 24x1o + 12x2e" --blocks 4 --rcut 5.0 --lr 3e-3 --batch 8 \
  --steps "${STEPS:-100000}" --minutes "${MINUTES:-270}" --eval-every 1000 --keep-every 20000 \
  --threads "$NT" --device "${DEVICE:-cuda}" ${EXTRA:-}
