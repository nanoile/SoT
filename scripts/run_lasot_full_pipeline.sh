#!/usr/bin/env bash
# 4-GPU LaSOT inference for OSTrack / PySOT / LightTrack + report figures.
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
DATA="${ROOT}/data/lasot"
RESULTS="${ROOT}/results"
PYTHON="${PYTHON:-/home/xdu/anaconda3/envs/zys_q/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

mkdir -p "${RESULTS}/logs" "${RESULTS}/figures" "${RESULTS}/tracking_results"
source "${ROOT}/scripts/env.sh"

echo "=== [0] LaSOT prep ==="
"${PYTHON}" "${ROOT}/scripts/generate_lasot_json.py"
ln -sfn "${DATA}" "${ROOT}/repos/pysot/testing_dataset/LaSOT"
ln -sfn "${DATA}" "${ROOT}/repos/LightTrack/dataset/LaSOT"

# OSTrack: scan available sequences on disk
"${PYTHON}" "${ROOT}/scripts/patch_ostrack_lasot.py" 2>/dev/null || true

SEQ_COUNT=$(find "${DATA}" -name groundtruth.txt 2>/dev/null | wc -l)
echo "LaSOT sequences available: ${SEQ_COUNT}"
if [ "${SEQ_COUNT}" -lt 1 ]; then
  echo "ERROR: No LaSOT sequences under ${DATA}"
  exit 1
fi

# PySOT region extension
if [ -d "${ROOT}/repos/pysot/toolkit/utils" ]; then
  (cd "${ROOT}/repos/pysot/toolkit/utils" && "${PYTHON}" setup.py build_ext --inplace) 2>/dev/null || true
fi

echo "=== [1/3] OSTrack vitb_384 (4 GPU) ==="
cd "${ROOT}/repos/OSTrack"
"${PYTHON}" tracking/test.py ostrack vitb_384_mae_32x4_ep300 \
  --dataset_name lasot --threads 8 --num_gpus 4 \
  2>&1 | tee "${RESULTS}/logs/ostrack_lasot.log"

echo "=== [2/3] PySOT SiamRPN++ r50 ==="
cd "${ROOT}/repos/pysot"
export PYTHONPATH="${ROOT}/repos/pysot:${PYTHONPATH:-}"
PYSOT_MODEL="${ROOT}/repos/pysot/experiments/siamrpn_r50_l234_dwxcorr/model.pth"
"${PYTHON}" tools/test.py \
  --dataset LaSOT \
  --config experiments/siamrpn_r50_l234_dwxcorr/config.yaml \
  --snapshot "${PYSOT_MODEL}" \
  2>&1 | tee "${RESULTS}/logs/pysot_lasot.log"
mkdir -p "${RESULTS}/LaSOT"
cp -r results/LaSOT/model "${RESULTS}/LaSOT/SiamRPNpp" 2>/dev/null || \
  cp -r results/LaSOT/* "${RESULTS}/LaSOT/" 2>/dev/null || true

echo "=== [3/3] LightTrack-Mobile ==="
cd "${ROOT}/repos/LightTrack"
"${PYTHON}" tracking/test_lighttrack.py \
  --arch LightTrackM_Subnet \
  --resume "${ROOT}/repos/LightTrack/snapshot/LightTrackM/LightTrackM.pth" \
  --dataset LaSOT \
  --path_name 'back_04502514044521042540+cls_211000022+reg_100000111_ops_32' \
  --stride 16 \
  2>&1 | tee "${RESULTS}/logs/lighttrack_lasot.log"
mkdir -p "${RESULTS}/LaSOT"
cp -r result/LaSOT/LightTrackM/* "${RESULTS}/LaSOT/LightTrack/" 2>/dev/null || \
  cp -r result/LaSOT/* "${RESULTS}/LaSOT/" 2>/dev/null || true

# Copy OSTrack tracking results to unified folder
mkdir -p "${RESULTS}/LaSOT/OSTrack"
cp -r "${RESULTS}/ostrack/test/tracking_results/ostrack/vitb_384_mae_32x4_ep300/"* "${RESULTS}/LaSOT/OSTrack/" 2>/dev/null || \
cp -r "${RESULTS}/ostrack/test/tracking_results/lasot/ostrack/"* "${RESULTS}/LaSOT/OSTrack/" 2>/dev/null || true

echo "=== [4] Generate figures & metrics ==="
"${PYTHON}" "${ROOT}/scripts/generate_report_figures.py" \
  2>&1 | tee "${RESULTS}/logs/figures.log"

echo "=== Done ==="
echo "Results: ${RESULTS}/"
echo "Figures: ${RESULTS}/figures/"
