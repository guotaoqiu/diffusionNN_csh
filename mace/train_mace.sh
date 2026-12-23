#!/bin/bash
# train_mace.sh - train a MACE potential from scratch on DFT frames with mace_run_train.
#
#   TRAIN=data/train.xyz VALID=data/valid.xyz TEST=data/test.xyz OUT=runs/mace_scratch bash mace/train_mace.sh
#   DRY=1 TRAIN=... bash mace/train_mace.sh        prints the command and stops
#
# Status: written from the documentation and the source of mace-torch 0.3.17. Only the command line has
# been checked (DRY=1); we have not trained a MACE model from scratch yet. The command follows the example
# of https://mace-docs.readthedocs.io/en/latest/guide/training.html
#
# With a few thousand frames or fewer, a fine-tuned foundation model (finetune_mace.sh) is usually the
# better start. Training from scratch is for a large set of your own, or for a small and fast model.
#
# Settings are environment variables:
#   TRAIN             training file: extended XYZ with REF_energy, REF_forces and, if you have it,
#                     REF_stress (mace/make_extxyz.py writes it)
#   VALID, TEST       validation and test files. Without VALID a tenth of TRAIN is taken at random.
#   NAME=mace_scratch name of the model; OUT=runs/$NAME is where everything is written
#   E0S=average       reference energies of the atoms. average: fitted to the training set by least squares.
#                     Better: the energies of isolated atoms from your DFT setting, as a text like
#                     "{1: -13.6, 8: -432.1}" or a .json file.
#   MODEL=MACE        MACE or ScaleShiftMACE (see the MACE documentation for the difference)
#   HIDDEN="128x0e + 128x1o"  size of the model; "256x0e" is the other size the documentation recommends
#   RMAX=5.0 INTERACTIONS=2 CORRELATION=3
#   LOSS=weighted     weighted: energy and forces. stress (or huber, universal): the stress as well; needs
#                     REF_stress in the frames. Take it if the cell will be free in your MD.
#   ENERGY_WEIGHT=1 FORCES_WEIGHT=100 STRESS_WEIGHT=1
#   EPOCHS=300        the documentation suggests EPOCHS x frames / BATCH of about 200,000 steps
#   STAGE_TWO=1       for the last quarter of the epochs the energy gets a larger weight ("stage two",
#                     --swa); STAGE_TWO_START sets the epoch at which it begins
#   BATCH=5 VALID_BATCH=5 LR=0.01 EMA_DECAY=0.99
#   DTYPE=float64 DEVICE=cuda SEED=1
#   CUEQ=0            1: train with the cuEquivariance kernels (they must be installed)
#   RESTART=1         go on from the last checkpoint in OUT if there is one
#   MACE_RUN_TRAIN=mace_run_train   the command
set -euo pipefail

abspath() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s/%s\n' "$PWD" "$1" ;; esac; }
file_or_word() { if [ -e "$1" ]; then abspath "$1"; else printf '%s\n' "$1"; fi; }

TRAIN=${TRAIN:?give TRAIN=the training file}
VALID=${VALID:-}
TEST=${TEST:-}
NAME=${NAME:-mace_scratch}
OUT=${OUT:-runs/$NAME}
E0S=${E0S:-average}
LOSS=${LOSS:-weighted}
EPOCHS=${EPOCHS:-300}
CMD=${MACE_RUN_TRAIN:-mace_run_train}

for f in "$TRAIN" "$VALID" "$TEST"; do
  [ -z "$f" ] || [ -s "$f" ] || { echo "no such file: $f"; exit 1; }
done

args=(
  --name="$NAME"
  --model_dir=. --checkpoints_dir=checkpoints --log_dir=logs --results_dir=results
  --train_file="$(abspath "$TRAIN")"
  --energy_key=REF_energy --forces_key=REF_forces --stress_key=REF_stress
  --E0s="$(file_or_word "$E0S")"
  --model="${MODEL:-MACE}"
  --hidden_irreps="${HIDDEN:-128x0e + 128x1o}"
  --r_max="${RMAX:-5.0}" --num_interactions="${INTERACTIONS:-2}" --correlation="${CORRELATION:-3}"
  --loss="$LOSS"
  --energy_weight="${ENERGY_WEIGHT:-1.0}" --forces_weight="${FORCES_WEIGHT:-100.0}"
  --lr="${LR:-0.01}"
  --ema --ema_decay="${EMA_DECAY:-0.99}"
  --amsgrad
  --batch_size="${BATCH:-5}" --valid_batch_size="${VALID_BATCH:-5}"
  --max_num_epochs="$EPOCHS"
  --default_dtype="${DTYPE:-float64}" --device="${DEVICE:-cuda}" --seed="${SEED:-1}"
)
if [ -n "$VALID" ]; then args+=(--valid_file="$(abspath "$VALID")"); else args+=(--valid_fraction=0.1); fi
[ -n "$TEST" ] && args+=(--test_file="$(abspath "$TEST")")
case "$LOSS" in
  stress|huber|universal) args+=(--compute_stress=True --stress_weight="${STRESS_WEIGHT:-1.0}" --error_table=PerAtomRMSEstressvirials) ;;
esac
[ "${STAGE_TWO:-1}" = 1 ] && args+=(--swa --start_swa="${STAGE_TWO_START:-$((EPOCHS * 3 / 4))}")
[ "${CUEQ:-0}" = 1 ] && args+=(--enable_cueq=True)
[ "${RESTART:-1}" = 1 ] && args+=(--restart_latest)

if [ "${DRY:-0}" = 1 ]; then
  echo "in $OUT:"; printf '  %s\n' "$CMD" "${args[@]}"; exit 0
fi
mkdir -p "$OUT"
cd "$OUT"
echo "### $(date): $CMD in $PWD"
printf '  %s\n' "${args[@]}"
"$CMD" "${args[@]}"
echo "### done $(date). Models in $PWD: $NAME.model$([ "${STAGE_TWO:-1}" = 1 ] && echo " and ${NAME}_stagetwo.model (after stage two)")"
