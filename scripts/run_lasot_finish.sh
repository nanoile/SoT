#!/usr/bin/env bash
# Finish LightTrack inference + copy results + generate report figures.
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
DATA="${ROOT}/data/lasot"
RESULTS="${ROOT}/results"
PYTHON="${PYTHON:-/home/xdu/anaconda3/envs/zys_q/bin/python}"
export CUDA_VISIBLE_DEVICES=0

mkdir -p "${RESULTS}/logs" "${RESULTS}/figures" "${RESULTS}/metrics" \
         "${RESULTS}/LaSOT/LightTrack" "${RESULTS}/LaSOT/OSTrack" "${RESULTS}/LaSOT/SiamRPNpp"
source "${ROOT}/scripts/env.sh"

"${PYTHON}" "${ROOT}/scripts/generate_lasot_json.py"
ln -sfn "${DATA}" "${ROOT}/repos/LightTrack/dataset/LaSOT"

# Ensure OSTrack / PySOT results are in unified folder
cp -n "${RESULTS}/ostrack/test/tracking_results/ostrack/vitb_384_mae_32x4_ep300/"*.txt \
   "${RESULTS}/LaSOT/OSTrack/" 2>/dev/null || true
cp -n "${ROOT}/repos/pysot/results/LaSOT/model/"*.txt \
   "${RESULTS}/LaSOT/SiamRPNpp/" 2>/dev/null || true

echo "=== LightTrack-Mobile (single GPU, 20 seq) ==="
cd "${ROOT}/repos/LightTrack"
rm -f result/LaSOT/LightTrackM/*.txt
"${PYTHON}" -u tracking/test_lighttrack.py \
  --arch LightTrackM_Subnet \
  --resume "${ROOT}/repos/LightTrack/snapshot/LightTrackM/LightTrackM.pth" \
  --dataset LaSOT \
  --path_name 'back_04502514044521042540+cls_211000022+reg_100000111_ops_32' \
  --stride 16 \
  2>&1 | tee "${RESULTS}/logs/lighttrack_lasot.log"

cp result/LaSOT/LightTrackM/*.txt "${RESULTS}/LaSOT/LightTrack/"

echo "=== Generate figures ==="
"${PYTHON}" "${ROOT}/scripts/generate_report_figures.py" \
  2>&1 | tee "${RESULTS}/logs/figures.log"

echo "=== Done ==="
