#!/usr/bin/env bash
set -euo pipefail
umask 077
p="${RCAC_SCRATCH:-/scratch/gilbreth/$USER}/btt-25-cw/v5-matrix-20261128"
task="${1:?Training array ID}_${SLURM_ARRAY_TASK_ID:?}"
job=$(sacct -X -nP -j "$task" -o JobID,JobIDRaw,State | awk -F'|' -v task="$task" '$1==task && $3=="COMPLETED" {print $2}')
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Missing completed training task: $task" >&2; exit 1; }
group="$p/runs/$job/study"
jq -e '.status == "complete"' "$group/metrics.json" >/dev/null
mkdir -p "$p/runs/$SLURM_JOB_ID"
for condition in "$group"/*; do
    [[ -d "$condition/checkpoints" ]] || continue
    jq -e '.status == "complete" and .trials == 926' "$condition/metrics.json" >/dev/null
    export BTT_V5_EXPANDED_ROOT="$p/runs/$SLURM_JOB_ID/${condition##*/}"
    bash "$p/scoring-source/hpc/gilbreth_v5_expanded.sh" "$condition"
done
