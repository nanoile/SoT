#!/usr/bin/env bash
# Download GOT-10k and LaSOT into /mnt/data/disk3/zyu_cv/data
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
DATA="${ROOT}/data"
PYTHON="${PYTHON:-/home/xdu/anaconda3/envs/zys_q/bin/python}"
mkdir -p "${DATA}" "${ROOT}/logs"

echo "Data root: ${DATA}"
echo "Using Python: ${PYTHON}"

# Prefer HuggingFace mirrors (see scripts/download_datasets.py)
if ! "${PYTHON}" -c "import huggingface_hub" 2>/dev/null; then
  "${PYTHON}" -m pip install -q huggingface_hub
fi

# Prefer ModelScope (China mirror); fallback HuggingFace
if [ -x "${ROOT}/scripts/download_lasot_modelscope.sh" ]; then
  bash "${ROOT}/scripts/download_lasot_modelscope.sh" 2>&1 | tee -a "${ROOT}/logs/download_datasets.log" || true
fi
"${PYTHON}" "${ROOT}/scripts/download_datasets.py" --dataset lasot 2>&1 | tee -a "${ROOT}/logs/download_datasets.log" || true

# Verify
check_got10k() { [ -f "${DATA}/got10k/train/list.txt" ] || [ -f "${DATA}/got10k/train/list.txt" ]; }
check_lasot() { [ -d "${DATA}/lasot/airplane" ] || [ -f "${DATA}/lasot/testing_set.txt" ]; }

check_got10k && echo "[OK] GOT-10k" || echo "[MISSING] GOT-10k"
check_lasot && echo "[OK] LaSOT" || echo "[MISSING] LaSOT"

if check_got10k || check_lasot; then
  "${PYTHON}" "${ROOT}/scripts/preprocess_data.py" --data_dir "${DATA}" || true
fi

df -h "${DATA}" || true
