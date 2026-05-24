#!/usr/bin/env bash
# Master setup script for the tracking comparison experiment (EXP.md)
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
DATA="${ROOT}/data"
LOG="${ROOT}/logs"
mkdir -p "${DATA}" "${LOG}" "${ROOT}/results" "${ROOT}/scripts"

echo "========== [1/5] Clone repositories =========="
bash "${ROOT}/scripts/01_clone_repos.sh" 2>&1 | tee "${LOG}/01_clone.log"

echo "========== [2/5] Create virtual environments =========="
bash "${ROOT}/scripts/02_create_venvs.sh" 2>&1 | tee "${LOG}/02_venv.log"

echo "========== [3/5] Install dependencies =========="
bash "${ROOT}/scripts/03_install_deps.sh" 2>&1 | tee "${LOG}/03_deps.log"

echo "========== [4/5] Download / link datasets =========="
bash "${ROOT}/scripts/04_download_data.sh" 2>&1 | tee "${LOG}/04_data.log"

echo "========== [5/5] Download pretrained weights =========="
bash "${ROOT}/scripts/05_download_weights.sh" 2>&1 | tee "${LOG}/05_weights.log"

echo ""
echo "Setup complete. Next steps:"
echo "  bash ${ROOT}/scripts/run_train_all.sh    # Fine-tune on GOT-10k"
echo "  bash ${ROOT}/scripts/run_eval_all.sh     # Evaluate on LaSOT"
echo "  bash ${ROOT}/scripts/run_profile_all.sh  # Params / FLOPs / FPS"
echo "  python ${ROOT}/scripts/collect_results.py"
