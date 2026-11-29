#!/usr/bin/env bash
set -euo pipefail
umask 077
export RCAC_SCRATCH="${RCAC_SCRATCH:-/scratch/gilbreth/${USER:?}}"
project="$RCAC_SCRATCH/btt-25-cw"
campaign="$project/v5-matrix-20261128"
root="$campaign/runs/${SLURM_JOB_ID:?}"
mkdir -p "$root"
scontrol show job -o "$SLURM_JOB_ID" > "$root/scheduler-start.txt"
source_dir="${BTT_V5_RANKER_SOURCE:-$campaign/ranker-source}"
test -s "$source_dir/scripts/decoder_server.py"
export PYTHONPATH="$source_dir/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 BTT_FLASHLIGHT_VARIANT=unlimited-label-patch
export BTT_STOP_FILE="$root/stop"
decoder="$project/environments/decoder/bin/python"
prefix=$(dirname "$(dirname "$(readlink -f "$decoder")")")
export LD_LIBRARY_PATH="$prefix/lib:$project/environments/kenlm/lib:$project/environments/kenlm/lib64:${LD_LIBRARY_PATH:-}"
cd "$project/workspace"
v4="$project/v4-rate-20261127"
jq -e 'select(.admitted and .strong_pilot_seconds >= 900) |
       {validated_pilot_seconds:.strong_pilot_seconds, trials:256, safety_margin:2,
        measured_p95_s:.measured_expanded_p95_s, setup_allowance_seconds:300} |
       .forecast_s=(.trials * .measured_p95_s * .safety_margin + .setup_allowance_seconds) |
       select(.forecast_s < 3250)' "$v4/runs/two-rate-expanded-12627738/study/admission.json" > "$root/admission.json"
"$project/environments/baseline/bin/python" -m btt25.v5_ranker \
    --config configs/local.yaml --registration "$campaign/source/configs/phone_edit_neural_v4.json" \
    --proposals "$campaign/source/configs/phone_edit_candidates_v4.json" --lexicon assets/local/lexicon.txt \
    --arpa runs/compact-a100/lm/train-3gram.arpa --train-text runs/compact-a100/lm/train-normalized.txt \
    --train-lm-manifest runs/compact-a100/lm/manifest.json --kenlm-model runs/compact-a100/lm/train-3gram.binary \
    --decoder-python "$decoder" --decoder-module-path "$project/v2/cache/flashlight-unlimited-12523602/site-packages" \
    --distil assets/local/distilgpt2 --cache "$v4/runs/phone-expanded-priors-12626054/study/candidate-scores.jsonl" \
    --output "$root/ranker"
