#!/usr/bin/env bash
set -euo pipefail
umask 077
project="${RCAC_SCRATCH:?}/btt-25-cw"
campaign="${BTT_RATE_CAMPAIGN:?}"
out="$campaign/saliency-${SLURM_JOB_ID:?}"
export PYTHONPATH="$campaign/source/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd "$project/workspace"
scontrol show job -o "$SLURM_JOB_ID" > "$out.scheduler.txt"
exec "$project/environments/baseline/bin/python" -m btt25.region_saliency \
    --config configs/local.yaml --output "$out"
