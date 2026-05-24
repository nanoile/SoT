#!/usr/bin/env bash
# Run remaining LightTrack sequences then generate figures.
set -euo pipefail
ROOT="/mnt/data/disk3/zyu_cv"
PYTHON="/home/xdu/anaconda3/envs/zys_q/bin/python"
export CUDA_VISIBLE_DEVICES=0
source "${ROOT}/scripts/env.sh"
cd "${ROOT}/repos/LightTrack"

for v in airplane-2 airplane-3 airplane-4 airplane-5 airplane-6 airplane-7 airplane-8 \
         airplane-19 airplane-20; do
  out="result/LaSOT/LightTrackM/${v}.txt"
  if [ -f "$out" ] && [ "$(wc -c < "$out")" -gt 100 ]; then
    echo "[skip] $v"
    continue
  fi
  rm -f "$out"
  echo "[run] $v"
  "$PYTHON" -u tracking/test_lighttrack.py \
    --arch LightTrackM_Subnet \
    --resume "${ROOT}/repos/LightTrack/snapshot/LightTrackM/LightTrackM.pth" \
    --dataset LaSOT \
    --path_name 'back_04502514044521042540+cls_211000022+reg_100000111_ops_32' \
    --stride 16 \
    --video "$v"
done

mkdir -p "${ROOT}/results/LaSOT/LightTrack"
cp result/LaSOT/LightTrackM/*.txt "${ROOT}/results/LaSOT/LightTrack/"
"$PYTHON" "${ROOT}/scripts/generate_report_figures.py"
echo "=== ALL DONE ==="
