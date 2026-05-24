#!/usr/bin/env bash
# Resume LaSOT pipeline from PySOT step (OSTrack already done).
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
DATA="${ROOT}/data/lasot"
RESULTS="${ROOT}/results"
PYTHON="${PYTHON:-/home/xdu/anaconda3/envs/zys_q/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

mkdir -p "${RESULTS}/logs" "${RESULTS}/figures" "${RESULTS}/metrics"
source "${ROOT}/scripts/env.sh"

"${PYTHON}" "${ROOT}/scripts/generate_lasot_json.py"
ln -sfn "${DATA}" "${ROOT}/repos/pysot/testing_dataset/LaSOT"
ln -sfn "${DATA}" "${ROOT}/repos/LightTrack/dataset/LaSOT"

mkdir -p "${RESULTS}/LaSOT/OSTrack"
cp -n "${RESULTS}/ostrack/test/tracking_results/ostrack/vitb_384_mae_32x4_ep300/"*.txt "${RESULTS}/LaSOT/OSTrack/" 2>/dev/null || true

echo "=== PySOT SiamRPN++ r50 ==="
cd "${ROOT}/repos/pysot"
export PYTHONPATH="${ROOT}/repos/pysot:${PYTHONPATH:-}"
"${PYTHON}" tools/test.py \
  --dataset LaSOT \
  --config experiments/siamrpn_r50_l234_dwxcorr/config.yaml \
  --snapshot experiments/siamrpn_r50_l234_dwxcorr/model.pth \
  2>&1 | tee "${RESULTS}/logs/pysot_lasot.log"

mkdir -p "${RESULTS}/LaSOT/SiamRPNpp"
cp -r results/LaSOT/model/*.txt "${RESULTS}/LaSOT/SiamRPNpp/" 2>/dev/null || true

echo "=== LightTrack-Mobile ==="
cd "${ROOT}/repos/LightTrack"
"${PYTHON}" tracking/test_lighttrack.py \
  --arch LightTrackM_Subnet \
  --resume "${ROOT}/repos/LightTrack/snapshot/LightTrackM/LightTrackM.pth" \
  --dataset LaSOT \
  --path_name 'back_04502514044521042540+cls_211000022+reg_100000111_ops_32' \
  --stride 16 \
  2>&1 | tee "${RESULTS}/logs/lighttrack_lasot.log"

mkdir -p "${RESULTS}/LaSOT/LightTrack"
cp -r result/LaSOT/LightTrackM/*.txt "${RESULTS}/LaSOT/LightTrack/" 2>/dev/null || true

echo "=== Generate figures ==="
"${PYTHON}" "${ROOT}/scripts/generate_report_figures.py" \
  2>&1 | tee "${RESULTS}/logs/figures.log"

echo "=== Done ==="
