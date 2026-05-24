#!/usr/bin/env bash
# Download LaSOT from ModelScope (git-lfs). Merges into data/lasot/
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
DATA="${ROOT}/data"
DL="${DATA}/downloads/modelscope"
TARGET="${DATA}/lasot"
PYTHON="${PYTHON:-/home/xdu/anaconda3/envs/zys_q/bin/python}"

mkdir -p "${DL}" "${TARGET}" "${ROOT}/logs"

echo "=== LaSOT download via ModelScope ==="
echo "Target: ${TARGET}"
df -h "${DATA}"

git lfs install

# Extension subset (15 categories, 150 videos, ~59GB) — user-provided card
EXT_REPO="${DL}/LaSOT_extension"
if [ ! -d "${EXT_REPO}/.git" ]; then
  echo "[CLONE] OmniData/LaSOT_extension ..."
  git clone "https://www.modelscope.cn/datasets/OmniData/LaSOT_extension.git" "${EXT_REPO}" \
    2>&1 | tee "${ROOT}/logs/lasot_modelscope_clone.log"
else
  echo "[OK] LaSOT_extension repo exists, pulling..."
  (cd "${EXT_REPO}" && git lfs pull) 2>&1 | tee -a "${ROOT}/logs/lasot_modelscope_clone.log"
fi

# Try full conference LaSOT if published on ModelScope (optional)
FULL_REPO="${DL}/LaSOT"
if [ ! -d "${FULL_REPO}/.git" ]; then
  echo "[TRY] OmniData/LaSOT (full conference, if available)..."
  if git clone "https://www.modelscope.cn/datasets/OmniData/LaSOT.git" "${FULL_REPO}" 2>&1 | tee -a "${ROOT}/logs/lasot_modelscope_clone.log"; then
    echo "[OK] Full LaSOT clone started"
  else
    echo "[SKIP] OmniData/LaSOT not available on ModelScope"
    rm -rf "${FULL_REPO}"
  fi
fi

merge_lasot_tree() {
  local src="$1"
  echo "[MERGE] ${src} -> ${TARGET}"
  # Common layouts: category/video/ or LaSOT/category/video/
  local root="${src}"
  if [ -d "${src}/LaSOT" ]; then root="${src}/LaSOT"; fi
  if [ -d "${src}/lasot" ]; then root="${src}/lasot"; fi
  for cat in "${root}"/*; do
    [ -d "${cat}" ] || continue
    cname=$(basename "${cat}")
    [[ "${cname}" == .* ]] && continue
    mkdir -p "${TARGET}/${cname}"
    for vid in "${cat}"/*; do
      [ -d "${vid}" ] || continue
      vname=$(basename "${vid}")
      if [ -f "${vid}/groundtruth.txt" ] && [ -d "${vid}/img" ]; then
        if [ -d "${TARGET}/${cname}/${vname}" ]; then
          echo "  skip existing ${cname}/${vname}"
        else
          cp -al "${vid}" "${TARGET}/${cname}/${vname}" 2>/dev/null || cp -r "${vid}" "${TARGET}/${cname}/${vname}"
          echo "  + ${cname}/${vname}"
        fi
      fi
    done
  done
}

[ -d "${EXT_REPO}" ] && merge_lasot_tree "${EXT_REPO}"
[ -d "${FULL_REPO}" ] && merge_lasot_tree "${FULL_REPO}"

echo "=== Regenerate LaSOT.json ==="
"${PYTHON}" "${ROOT}/scripts/generate_lasot_json.py" 2>&1 | tee -a "${ROOT}/logs/lasot_modelscope_clone.log"

echo "=== Summary ==="
find "${TARGET}" -name groundtruth.txt 2>/dev/null | wc -l | xargs echo "sequences:"
du -sh "${TARGET}" "${EXT_REPO}" 2>/dev/null
ls "${TARGET}" | head -20
