#!/usr/bin/env bash
# Run the full experiment pipeline end-to-end.
set -euo pipefail
ROOT="/mnt/data/disk3/zyu_cv"

bash "${ROOT}/scripts/run_train_all.sh" 2>&1 | tee "${ROOT}/logs/train.log"
bash "${ROOT}/scripts/run_eval_all.sh" 2>&1 | tee "${ROOT}/logs/eval.log"
bash "${ROOT}/scripts/run_profile_all.sh" 2>&1 | tee "${ROOT}/logs/profile.log"
python3 "${ROOT}/scripts/collect_results.py" | tee "${ROOT}/logs/collect.log"

echo "Full experiment pipeline finished. See ${ROOT}/results/evaluation_table.md"
