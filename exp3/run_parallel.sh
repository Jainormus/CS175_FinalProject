#!/usr/bin/env bash
# Runs experiment 3 as one worker per seed (2 torch threads each), then the analysis.
# Usage from the project root:  bash exp3/run_parallel.sh            (all students)
#                               bash exp3/run_parallel.sh cnn lstm   (subset of students)
set -u
PY=.venv/Scripts/python.exe
L=exp3/results; mkdir -p "$L"
STUDENTS=${*:-mlp cnn lstm}
for s in 0 1 2; do
  $PY -m exp3.run_experiment full --students $STUDENTS --seeds $s --threads 2 --no-analyze > "$L/run_s$s.log" 2>&1 &
done
wait
$PY -m exp3.run_experiment analyze > "$L/analyze.log" 2>&1
echo "done: see $L/analyze.log"
