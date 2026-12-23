#!/bin/bash
# finetune_mace.sh - fine-tune a MACE foundation model on DFT frames with mace_run_train.
#
#   TRAIN=data/train.xyz VALID=data/valid.xyz TEST=data/test.xyz OUT=runs/mace_ft bash mace/finetune_mace.sh
#   DRY=1 TRAIN=... bash mace/finetune_mace.sh        prints the command and stops
#
# Status: written from the documentation and the source of mace-torch 0.3.17. Only the command line has
# been checked (DRY=1); we have not run a fine-tuning with it yet. The settings follow the MACE
# documentation:
#   https://mace-docs.readthedocs.io/en/latest/guide/finetuning.html
#   https://mace-docs.readthedocs.io/en/latest/guide/finetuning_guidance.html
#   https://mace-docs.readthedocs.io/en/latest/guide/multihead_finetuning.html
# The documentation calls fine-tuning experimental, so compare the options with "mace_run_train --help"
# of the version you have.
#
# Two ways, chosen by REPLAY:
#   REPLAY empty      plain ("naive") fine-tuning: all weights train on your frames alone.
#   REPLAY=FILE|NAME  fine-tuning with replay ("multihead"): frames from the data of the foundation model
#                     train along in a second head, so the model stays closer to what it was. The MACE
#                     documentation describes this as the more stable of the two in MD, at several times
#                     the cost. The loss is then the "universal" one of MACE, whatever LOSS says, and MACE
#                     sets the learning rate itself (1e-4).
#
# Settings are environment variables:
#   TRAIN             training file: extended XYZ with REF_energy, REF_forces and, if you have it,
#                     REF_stress (mace/make_extxyz.py writes it)
#   VALID, TEST       validation and test files. Without VALID a tenth of TRAIN is taken at random.
#   NAME=mace_ft      name of the model; OUT=runs/$NAME is where everything is written
#   FOUNDATION=mh-1   keyword of a foundation model (mh-1: MACE-MH-1) or the path of a .model file
#   FOUNDATION_HEAD=omat_pbe   head of a foundation model with several heads to start from; empty for a
#                     model with one head. Take the head whose DFT setting is nearest to yours.
#   E0S=estimated     reference energies of the atoms. estimated: taken from the foundation model and your
#                     frames. Better where you have them: the energies of isolated atoms from your own DFT
#                     setting, as a text like "{1: -13.6, 8: -432.1}" or a .json file. Not "average".
#   LOSS=weighted     weighted: energy and forces. stress (or huber, universal): the stress as well; needs
#                     REF_stress in the frames. Take it if the cell will be free in your MD.
#   ENERGY_WEIGHT=10 FORCES_WEIGHT=10 STRESS_WEIGHT=10
#   LR=0.001 EMA_DECAY=0.999 CLIP_GRAD=1.0      (plain fine-tuning)
#   EPOCHS=10 BATCH=2 VALID_BATCH=2
#   DTYPE=float64 DEVICE=cuda SEED=1
#   CUEQ=0            1: train with the cuEquivariance kernels (less memory; they must be installed)
#   RESTART=1         go on from the last checkpoint in OUT if there is one. For a new start from the
#                     foundation model take a new OUT.
#   REPLAY            a file with frames of the data the foundation model was trained on (the release page
#                     of ACEsuit/mace-foundations has such files), or one of the names mp, omat, matpes_pbe,
#                     matpes_r2scan, for which mace_run_train fetches a set itself
#   REPLAY_SAMPLES=10000 REPLAY_SELECT=fps REPLAY_WEIGHT=1.0
#   ATOMIC_NUMBERS    with REPLAY: the elements of your frames, like "[1, 8, 14, 20]" (make_extxyz.py prints it)
#   MACE_RUN_TRAIN=mace_run_train   the command
set -euo pipefail

abspath() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s/%s\n' "$PWD" "$1" ;; esac; }
file_or_word() { if [ -e "$1" ]; then abspath "$1"; else printf '%s\n' "$1"; fi; }

TRAIN=${TRAIN:?give TRAIN=the training file}
VALID=${VALID:-}
TEST=${TEST:-}
NAME=${NAME:-mace_ft}
OUT=${OUT:-runs/$NAME}
FOUNDATION=${FOUNDATION:-mh-1}
FOUNDATION_HEAD=${FOUNDATION_HEAD-omat_pbe}
E0S=${E0S:-estimated}
LOSS=${LOSS:-weighted}
REPLAY=${REPLAY:-}
CMD=${MACE_RUN_TRAIN:-mace_run_train}

for f in "$TRAIN" "$VALID" "$TEST"; do
  [ -z "$f" ] || [ -s "$f" ] || { echo "no such file: $f"; exit 1; }
done
if [ "$E0S" = average ]; then echo "E0S=average is not for fine-tuning: use estimated or the energies of isolated atoms"; exit 1; fi

args=(
  --name="$NAME"
  --model_dir=. --checkpoints_dir=checkpoints --log_dir=logs --results_dir=results
  --foundation_model="$(file_or_word "$FOUNDATION")"
  --train_file="$(abspath "$TRAIN")"
  --energy_key=REF_energy --forces_key=REF_forces --stress_key=REF_stress
  --E0s="$(file_or_word "$E0S")"
  --energy_weight="${ENERGY_WEIGHT:-10.0}" --forces_weight="${FORCES_WEIGHT:-10.0}"
  --weight_decay=0.0
  --scaling=rms_forces_scaling
  --amsgrad
  --clip_grad="${CLIP_GRAD:-1.0}"
  --batch_size="${BATCH:-2}" --valid_batch_size="${VALID_BATCH:-2}"
  --max_num_epochs="${EPOCHS:-10}"
  --default_dtype="${DTYPE:-float64}" --device="${DEVICE:-cuda}" --seed="${SEED:-1}"
)
[ -n "$FOUNDATION_HEAD" ] && args+=(--foundation_head="$FOUNDATION_HEAD")
if [ -n "$VALID" ]; then args+=(--valid_file="$(abspath "$VALID")"); else args+=(--valid_fraction=0.1); fi
[ -n "$TEST" ] && args+=(--test_file="$(abspath "$TEST")")
[ "${CUEQ:-0}" = 1 ] && args+=(--enable_cueq=True)
[ "${RESTART:-1}" = 1 ] && args+=(--restart_latest)

if [ -z "$REPLAY" ]; then
  args+=(--multiheads_finetuning=False --loss="$LOSS" --lr="${LR:-0.001}" --ema --ema_decay="${EMA_DECAY:-0.999}")
  case "$LOSS" in
    stress|huber|universal) args+=(--compute_stress=True --stress_weight="${STRESS_WEIGHT:-10.0}" --error_table=PerAtomRMSEstressvirials) ;;
  esac
else
  ATOMIC_NUMBERS=${ATOMIC_NUMBERS:?with REPLAY give ATOMIC_NUMBERS, like "[1, 8, 14, 20]"}
  args+=(--multiheads_finetuning=True --pt_train_file="$(file_or_word "$REPLAY")"
         --num_samples_pt="${REPLAY_SAMPLES:-10000}" --subselect_pt="${REPLAY_SELECT:-fps}" --filter_type_pt=combinations
         --weight_pt_head="${REPLAY_WEIGHT:-1.0}" --atomic_numbers="$ATOMIC_NUMBERS"
         --compute_stress=True --stress_weight="${STRESS_WEIGHT:-10.0}" --error_table=PerAtomRMSEstressvirials)
fi

if [ "${DRY:-0}" = 1 ]; then
  echo "in $OUT:"; printf '  %s\n' "$CMD" "${args[@]}"; exit 0
fi
mkdir -p "$OUT"
cd "$OUT"
echo "### $(date): $CMD in $PWD"
printf '  %s\n' "${args[@]}"
"$CMD" "${args[@]}"
echo "### done $(date). Model: $PWD/$NAME.model"
