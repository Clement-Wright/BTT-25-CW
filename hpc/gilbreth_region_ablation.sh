#!/usr/bin/env bash
set -euo pipefail
umask 077
project="${RCAC_SCRATCH:?}/btt-25-cw"
campaign="${BTT_RATE_CAMPAIGN:?}"
source_dir="$campaign/source"
export BTT_RATE_CAMPAIGN BTT_V5_SOURCE="$source_dir" BTT_RATE_SCORE_SOURCE="$source_dir"
export BTT_V5_RUNNER=btt25.region_ablation

index="${SLURM_ARRAY_TASK_ID:?}"
python="$project/environments/baseline/bin/python"
condition=$(PYTHONPATH="$source_dir/src" "$python" -c \
    'import sys; from btt25.region_ablation import conditions; print(tuple(conditions())[int(sys.argv[1])])' "$index")
root="$campaign/runs/${SLURM_JOB_ID:?}"
bash "$source_dir/hpc/gilbreth_v5_matrix.sh" --condition "$condition"
jq -e '.status == "complete" and .trials == 926' "$root/study/metrics.json" >/dev/null
exec bash "$source_dir/hpc/gilbreth_v5_expanded.sh" "$root/study"
