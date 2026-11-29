#!/usr/bin/env bash
set -euo pipefail
umask 077
p="${RCAC_SCRATCH:-/scratch/gilbreth/$USER}/btt-25-cw/v5-matrix-20261128"
source_job="${1:?Completed training job ID}"
shift
[[ "$source_job" =~ ^[0-9]+$ ]] || exit 2
group="$p/runs/$source_job/study"
(( $# > 0 )) || exit 2
jq -e '.status == "complete"' "$group/metrics.json" >/dev/null
for name in "$@"; do
    [[ "$name" =~ ^[a-z0-9_]+$ ]] || exit 2
    condition="$group/$name"
    jq -e '.status == "complete" and .trials == 926' "$condition/metrics.json" >/dev/null
    export BTT_V5_EXPANDED_ROOT="$p/runs/${SLURM_JOB_ID:?}/$name"
    bash "$p/scoring-source/hpc/gilbreth_v5_expanded.sh" "$condition"
done
