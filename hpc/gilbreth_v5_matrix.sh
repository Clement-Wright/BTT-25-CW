#!/usr/bin/env bash
set -euo pipefail
umask 077
project="${RCAC_SCRATCH:-/scratch/gilbreth/${USER:?}}/btt-25-cw"
export RCAC_SCRATCH="${RCAC_SCRATCH:-/scratch/gilbreth/${USER:?}}"
campaign="${BTT_RATE_CAMPAIGN:-$project/v5-matrix-20261128}"
out="$campaign/runs/${SLURM_JOB_ID:?}"
mkdir -p "$out"
scontrol show job -o "$SLURM_JOB_ID" > "$out/scheduler-start.txt"
source_dir="${BTT_V5_SOURCE:-$campaign/source}"
entry="${BTT_V5_RUNNER:-btt25.v5_matrix}"
test -s "$source_dir/scripts/decoder_server.py"
export PYTHONPATH="$source_dir/src"
export BTT_FLASHLIGHT_VARIANT=unlimited-label-patch
export BTT_STOP_FILE="$out/stop"
export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
decoder="$project/environments/decoder/bin/python"
prefix=$(dirname "$(dirname "$(readlink -f "$decoder")")")
export LD_LIBRARY_PATH="$prefix/lib:$project/environments/kenlm/lib:$project/environments/kenlm/lib64:${LD_LIBRARY_PATH:-}"
cd "$project/workspace"
trap 'touch "$BTT_STOP_FILE"' USR1 TERM INT
"$project/environments/baseline/bin/python" -m "$entry" \
    --config configs/local.yaml --lexicon assets/local/lexicon.txt \
    --kenlm-model runs/compact-a100/lm/train-3gram.binary --decoder-python "$decoder" \
    --decoder-module-path "$project/v2/cache/flashlight-unlimited-12523602/site-packages" \
    --corpus-metadata assets/local/corpus_metadata.csv --output "$out/study" "$@" &
child=$!
while true; do
    status=0
    wait "$child" || status=$?
    if ! kill -0 "$child" 2>/dev/null; then exit "$status"; fi
done
