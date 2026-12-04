#!/usr/bin/env bash
set -eo pipefail
source /cache/hzk/rsi/dep/activate.sh
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HCCL_DETERMINISTIC=true CLOSE_MATMUL_K_SHIFT=1
export ASCEND_GLOBAL_LOG_LEVEL=3
python -m my.run "$@"
