#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 ]]; then
  echo "usage: $0 <benchmark-binary> <stage> <kernel-regex> <launch-skip> <report-name>" >&2
  exit 2
fi

benchmark_binary=$1
stage_name=$2
kernel_regex=$3
launch_skip=$4
report_name=$5
mkdir -p results/raw

LAB_STAGE="$stage_name" ncu \
  --target-processes all \
  --kernel-name-base demangled \
  --kernel-name "regex:$kernel_regex" \
  --launch-skip "$launch_skip" \
  --launch-count 1 \
  --cache-control none \
  --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section SchedulerStats \
  --section Occupancy \
  --section WarpStateStats \
  --export "results/raw/$report_name" \
  --force-overwrite \
  "$benchmark_binary"

