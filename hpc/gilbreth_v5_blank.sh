#!/usr/bin/env bash
set -euo pipefail
umask 077
export RCAC_SCRATCH="${RCAC_SCRATCH:-/scratch/gilbreth/${USER:?}}"
project="$RCAC_SCRATCH/btt-25-cw"
campaign="$project/v5-matrix-20261128"
root="$campaign/runs/${SLURM_JOB_ID:?}"
mkdir -p "$root"
scontrol show job -o "$SLURM_JOB_ID" > "$root/scheduler-start.txt"
export PYTHONPATH="$campaign/blank-source/src:$campaign/source/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export BTT_FLASHLIGHT_VARIANT=unlimited-label-patch BTT_STOP_FILE="$root/stop"
decoder="$project/environments/decoder/bin/python"
prefix=$(dirname "$(dirname "$(readlink -f "$decoder")")")
export LD_LIBRARY_PATH="$prefix/lib:$project/environments/kenlm/lib:$project/environments/kenlm/lib64:${LD_LIBRARY_PATH:-}"
cd "$project/workspace"
"$project/environments/baseline/bin/python" "$campaign/blank-source/src/btt25/v5_blank.py" \
    --config configs/local.yaml --lexicon assets/local/lexicon.txt \
    --kenlm-model runs/compact-a100/lm/train-3gram.binary --decoder-python "$decoder" \
    --decoder-module-path "$project/v2/cache/flashlight-unlimited-12523602/site-packages" \
    --output "$root/blank" "$@"
