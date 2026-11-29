#!/usr/bin/env bash
set -euo pipefail
umask 077
export RCAC_SCRATCH="${RCAC_SCRATCH:-/scratch/gilbreth/${USER:?}}"
project="$RCAC_SCRATCH/btt-25-cw"
campaign="${BTT_RATE_CAMPAIGN:-$project/v5-matrix-20261128}"
source_dir="${BTT_RATE_SCORE_SOURCE:-$campaign/source}"
root="${BTT_V5_EXPANDED_ROOT:-$campaign/runs/${SLURM_JOB_ID:?}}"
mkdir -p "$root"
scontrol show job -o "$SLURM_JOB_ID" > "$root/scheduler-start.txt"
export PYTHONPATH="$source_dir/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 BTT_FLASHLIGHT_VARIANT=unlimited-label-patch
export BTT_STOP_FILE="$root/stop"
decoder="$project/environments/decoder/bin/python"
prefix=$(dirname "$(dirname "$(readlink -f "$decoder")")")
export LD_LIBRARY_PATH="$prefix/lib:$project/environments/kenlm/lib:$project/environments/kenlm/lib64:${LD_LIBRARY_PATH:-}"
cd "$project/workspace"
v4="$project/v4-rate-20261127/runs/phone-expanded-timing-12626215/study/metrics.json"
condition="${1:?Completed matrix condition directory}"
clock=$(jq -er '(.contract.emission_ms // (.contract.grid_ms * .contract.stride)) | select(.>0)' "$condition/metrics.json")
jq -e --argjson clock "$clock" 'select(.status=="complete" and .timing.expanded_alignment.requests==72) |
       {p95_s:.timing.expanded_alignment.p.p95, safety_margin:1.5, n:926, setup_save_allowance_s:150} |
       .frame_multiplier=([1, (80/$clock)]|max) |
       .forecast_s=(.p95_s*.n*.safety_margin*.frame_multiplier+.setup_save_allowance_s) |
       .budget_s=([1350, (.forecast_s+180|ceil)]|max)' "$v4" > "$root/admission.json"
budget=$(jq -er '.budget_s' "$root/admission.json")
"$project/environments/baseline/bin/python" -m btt25.phone_word_inference \
    --config configs/local.yaml --registration "$source_dir/configs/phone_edit_neural_v4.json" \
    --proposal-config "$source_dir/configs/phone_edit_candidates_v4.json" --lexicon assets/local/lexicon.txt \
    --arpa runs/compact-a100/lm/train-3gram.arpa --training-text runs/compact-a100/lm/train-normalized.txt \
    --train-lm-manifest runs/compact-a100/lm/manifest.json --kenlm-model runs/compact-a100/lm/train-3gram.binary \
    --decoder-python "$decoder" --decoder-module-path "$project/v2/cache/flashlight-unlimited-12523602/site-packages" \
    --distil assets/local/distilgpt2 --matrix-cache "$condition" \
    --partition val --output "$root/expanded" --max-seconds "$budget"
