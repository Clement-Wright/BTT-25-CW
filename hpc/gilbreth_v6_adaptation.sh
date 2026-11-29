#!/usr/bin/env bash
set -euo pipefail
umask 077
export RCAC_SCRATCH="${RCAC_SCRATCH:-/scratch/gilbreth/${USER:?}}"
export BTT_RATE_CAMPAIGN="${BTT_RATE_CAMPAIGN:-$RCAC_SCRATCH/btt-25-cw/v6-adaptation-20261129}"
export BTT_V5_SOURCE="${BTT_V6_SOURCE:-$BTT_RATE_CAMPAIGN/source}"
export BTT_V5_RUNNER=btt25.v6_adaptation
export PYTHONPATH="$BTT_V5_SOURCE/src"

mode="${1:?Use train or expanded}"
shift
index="${SLURM_ARRAY_TASK_ID:?}"
[[ "$index" =~ ^[0-9]+$ ]]
python="$RCAC_SCRATCH/btt-25-cw/environments/baseline/bin/python"
condition=$("$python" -c 'import sys; from btt25.v6_adaptation import CONDITIONS; print(tuple(CONDITIONS)[int(sys.argv[1])])' "$index")
case "$mode" in
    train)
        exec bash "$BTT_V5_SOURCE/hpc/gilbreth_v5_matrix.sh" --conditions "$condition" \
            --updates 4096 --pilot-seconds 900 --max-seconds 10440 "$@"
        ;;
    expanded)
        training_array="${1:?Training array ID}"
        [[ "$training_array" =~ ^[0-9]+$ ]]
        task="${training_array}_${index}"
        job=$(sacct -X -nP -j "$task" -o JobID,JobIDRaw,State |
              awk -F'|' -v task="$task" '$1==task && $3=="COMPLETED" {print $2}')
        [[ "$job" =~ ^[0-9]+$ ]]
        dir="$BTT_RATE_CAMPAIGN/runs/$job/study/$condition"
        jq -e --argjson updates "${BTT_V6_EXPECT_UPDATES:-4096}" \
            '.status == "complete" and .trials == 926 and .updates == $updates' "$dir/metrics.json" >/dev/null
        export BTT_RATE_SCORE_SOURCE="$BTT_V5_SOURCE"
        exec bash "$BTT_V5_SOURCE/hpc/gilbreth_v5_expanded.sh" "$dir"
        ;;
    *) exit 2;;
esac
