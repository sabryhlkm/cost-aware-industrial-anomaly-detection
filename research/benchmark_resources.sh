#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
for category in bottle metal_nut leather; do
    bash research/run.sh -m research.resource_benchmark "$category" baseline cpu
    bash research/run.sh -m research.resource_benchmark "$category" patchcore cpu
done
# Wait for an idle accelerator rather than benchmarking alongside another job.
idle=0
for attempt in {1..180}; do
    read -r free util < <(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F, 'NR==1 {print $1, $2}')
    if (( free >= 6144 && util <= 10 )); then
        idle=$((idle + 1))
        if (( idle >= 3 )); then break; fi
    else
        idle=0
    fi
    sleep 5
done
if (( idle < 3 )); then echo "GPU remained active; GPU benchmark skipped" >&2; exit 2; fi
nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv > .runtime/logs/review-gpu-start.csv
for category in bottle metal_nut leather; do
    bash research/run.sh -m research.resource_benchmark "$category" patchcore cuda
done
nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv > .runtime/logs/review-gpu-end.csv
