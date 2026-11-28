#!/usr/bin/env bash
# AHC024 grader calibration on ONE production host (v6e), at production load: BOXES candidate boxes
# graded at once, each with SLOTS one-core case slots + a coordinator core (2 x 64 = the 130 of a v6e
# host's 132-core grading pool). Census mode: every case runs, so the report shows per-case CPU/wall,
# the ALE-Bench max(wall,CPU) TLE count, wall-only overruns and local-vs-recorded scores.
#
#   ahc_calibrate.sh <out-dir> <programs-dir> [suite=private] [reps=3]
#   python3 tpu/science/ops/ahc_calibration_report.py <out-dir> v6e
#
# Programs: <programs-dir>/*.cpp plus index.json (recorded ALE-Bench scores), e.g. a copy of
# rq4-local/newproblems/build/ahc024/calib/programs made by its extract_leaderboard.py.
# Boxes are whole physical cores (FIRST_CORE = whole-core index): on SMT hosts choose BOXES x (SLOTS + 1) <= the
# host's whole cores (v6e 90, v5p 104); a box that does not fit stops the script.
# Not for a host that is grading live candidates: it holds 130 cores for ~1 min per program x reps.
set -euo pipefail
OUT=$(realpath -m "$1"); PROGS=$(realpath "$2"); SUITE=${3:-private}; REPS=${4:-3}
BOXES=${BOXES:-2}; SLOTS=${SLOTS:-64}; FIRST=${FIRST_CORE:-${FIRST_CPU:-48}}   # FIRST = whole-core index
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
PY=${PYTHON:-$ROOT/.science/venv/bin/python}
TOOLCHAIN=${AHC_TOOLCHAIN:-$ROOT/.science/ahc-toolchain}
mkdir -p "$OUT/runs/v6e" "$OUT/calib"
ln -sfn "$PROGS" "$OUT/calib/programs"
lscpu | grep -E 'Model name|Thread|Core|Socket' > "$OUT/lscpu.txt"
cd "$ROOT"
mapfile -t programs < <(ls "$PROGS"/*.cpp)
for rep in $(seq 1 "$REPS"); do
  for ((i = 0; i < ${#programs[@]}; i += BOXES)); do
    for ((b = 0; b < BOXES && i + b < ${#programs[@]}; b++)); do
      prog=${programs[$((i + b))]}; name=$(basename "${prog%.cpp}")
      # Whole physical cores (each with its SMT sibling), never a CPU-number range: on SMT hosts a range like
      # 48-112 holds no whole core (siblings are n + 90 on v6e, n + 104 on v5p).
      box=$(PYTHONPATH="$ROOT" "$PY" -m tpu.science.ahc_readiness box --first $((FIRST + b * (SLOTS + 1))) --cores $((SLOTS + 1)))
      W="$OUT/runs/v6e/$name-$SUITE-$rep"; rm -rf "$W"
      PYTHONPATH="$ROOT" "$PY" -m tpu.science.ahc grade --toolchain "$TOOLCHAIN" --source "$prog" --work "$W" \
        --cpus "$box" --cache "$OUT/compile-cache" --suite "$SUITE" --keep-going --no-source-cap \
        > "$W.log" 2>&1 &
    done
    wait
    tail -qn1 "$OUT"/runs/v6e/*-"$SUITE"-"$rep".log 2>/dev/null | tail -n "$BOXES"
  done
done
