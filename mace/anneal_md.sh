#!/bin/bash
# anneal_md.sh - a heating and cooling schedule as a chain of calls of "mace_md.py run".
#
#   XYZ=start.extxyz OUT=runs/anneal \
#   SCHEDULE="300:4000 1500:40000 1200:8000 900:8000 600:8000 300:20000" \
#   MD_OPTS="--model mh-1 --head omat_pbe --dtype float32 --cueq" bash mace/anneal_md.sh
#
# SCHEDULE is a list of TEMPERATURE:STEPS. Every entry adds STEPS steps at TEMPERATURE (K) to the one run
# in OUT: the driver goes on from OUT/restart.npz with the velocities it had and the new thermostat
# temperature, and thermo.csv and traj.extxyz grow. Cooling is a staircase of such entries.
# MD_OPTS goes to every call (model, head, time step, "--baro-rate 0" for a fixed cell, ...).
# Called again after a job was cut off, the script goes on where the run stopped. With --max-seconds in
# MD_OPTS a call can end before its entry is finished; the script then stops and is called again.
#
# Status: the chaining is tested with the Lennard-Jones stand-in (--mock). We have not run a schedule with
# MACE yet, and the numbers above are placeholders: the temperatures and times that turn a given material
# into a sound amorphous structure have to be found for it. The driver stops a run as unstable above 3000 K.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
XYZ=${XYZ:?give XYZ=the start structure (a file that ASE reads)}
OUT=${OUT:?give OUT=the folder of the run}
SCHEDULE=${SCHEDULE:?give SCHEDULE, like "300:4000 1500:40000 300:20000"}
MD_OPTS=${MD_OPTS:-}
PY=${PYTHON:-python}

total=0
for entry in $SCHEDULE; do
  temp=${entry%%:*}
  steps=${entry##*:}
  total=$((total + steps))
  echo "=== $steps steps at $temp K, up to step $total"
  # shellcheck disable=SC2086
  "$PY" "$HERE/mace_md.py" run --xyz "$XYZ" --out "$OUT" --steps "$total" --temp "$temp" $MD_OPTS || {
    rc=$?; echo "the run stopped with code $rc (3: not stable) at the entry $entry"; exit $rc; }
  at=$("$PY" -c "import numpy, sys; print(int(numpy.load(sys.argv[1])['step']))" "$OUT/restart.npz")
  if [ "$at" -lt "$total" ]; then
    echo "the run is at step $at of $total for the entry $entry: call this script again to go on"; exit 0
  fi
done
echo "=== schedule done: $total steps. Last structure: $OUT/last.extxyz"
