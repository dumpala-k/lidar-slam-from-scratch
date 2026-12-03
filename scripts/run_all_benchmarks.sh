#!/usr/bin/env bash
# Reproduce every number in the README results table: each config on 4 random cities (seeds 0-3).
# Runs in parallel; ~6 min on an 11-core laptop.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
SEEDS="${SEEDS:-0 1 2 3}"
mkdir -p logs
run() {  # name, args...
  local name=$1; shift
  for s in $SEEDS; do
    local plot="--no-plot"; [ "$s" = 0 ] && plot=""
    "$PY" -W ignore scripts/benchmark_synthetic.py --seed "$s" $plot --out "docs/$name/seed$s" "$@" \
      > "logs/$(echo "$name" | tr / _)_seed$s.log" 2>&1 || echo "FAILED: $name seed $s (see logs/)" &
  done
}
run day1/naive
run day1/no_ground --ground-z -1.5
run day2/kiss_icp --method kiss
run day2/ablation_fixed_threshold --method kiss --no-adaptive
run day2/ablation_no_kernel --method kiss --no-kernel
run day2/failure_flat_attitude --method kiss --jitter 0
run day2/failure_cold_start_at_speed --method kiss --ramp 0
wait
"$PY" scripts/summarize.py docs
