#!/usr/bin/env bash
set -euo pipefail
umask 077
project="${RCAC_SCRATCH:?}/btt-25-cw"
campaign="${BTT_RATE_CAMPAIGN:?}"
export PYTHONPATH="$campaign/source/src"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
out="$campaign/analysis-${SLURM_JOB_ID:?}"
python="$project/environments/baseline/bin/python"
cd "$project/workspace"
"$python" "$campaign/source/scripts/render_region_ablation.py" "$campaign/runs" "$out" --skip-plot "$@"
scontrol show job -o "$SLURM_JOB_ID" > "$out/scheduler-start.txt"
"$python" "$campaign/source/scripts/analyze_region_phones.py" --config configs/local.yaml \
    --runs "$campaign/runs" --output "$out/phone_contrasts.csv"
