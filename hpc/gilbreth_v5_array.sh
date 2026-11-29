#!/usr/bin/env bash
set -euo pipefail
campaign="${RCAC_SCRATCH:?}/btt-25-cw/v5-matrix-20261128"
cd "$campaign/source"
export PYTHONPATH="$PWD/src"

mapfile -t groups < <("${RCAC_SCRATCH}/btt-25-cw/environments/baseline/bin/python" - <<'PY'
from btt25.v5_matrix import SPECS, PRIORITY
primary = (PRIORITY[:4], PRIORITY[4:8], PRIORITY[8:])
matrix = [name for name in SPECS if name not in PRIORITY]
for group in (*primary, *(matrix[i:i+4] for i in range(0, len(matrix), 4))):
    print(" ".join(group))
PY
)
read -ra conditions <<<"${groups[${SLURM_ARRAY_TASK_ID:?}]:?No registered group}"
exec bash hpc/gilbreth_v5_matrix.sh --conditions "${conditions[@]}" \
    --updates 2048 --pilot-seconds 900 --max-seconds 7100
