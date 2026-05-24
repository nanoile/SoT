#!/usr/bin/env bash
# Run One-Pass Evaluation (OPE) on LaSOT for all three trackers.
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
REPOS="${ROOT}/repos"
DATA="${ROOT}/data"
NGPU="${NGPU:-4}"
THREADS="${THREADS:-16}"

if [ ! -d "${DATA}/lasot" ]; then
    echo "ERROR: LaSOT not found at ${DATA}/lasot"
    exit 1
fi

echo "========== OSTrack on LaSOT =========="
cd "${REPOS}/OSTrack"
source venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Prefer fine-tuned checkpoint; fall back to official pretrained
CONFIG="vitb_256_mae_ce_unified_exp"
if [ ! -d "${ROOT}/results/ostrack/checkpoints/train/ostrack" ]; then
    CONFIG="vitb_256_mae_ce_32x4_got10k_ep100"
    echo "[INFO] Using official config ${CONFIG} (pretrained weights)"
fi

python tracking/test.py ostrack "${CONFIG}" \
    --dataset lasot \
    --threads "${THREADS}" \
    --num_gpus "${NGPU}"

python tracking/analysis_results.py

echo "========== SiamRPN++ (PySOT) on LaSOT =========="
if [ -d "${REPOS}/SiamRPNpp" ] && [ -f "${REPOS}/SiamRPNpp/tools/test.py" ]; then
    cd "${REPOS}/SiamRPNpp"
    source venv/bin/activate
    python tools/test.py \
        --dataset LaSOT \
        --config experiments/siamrpn_r50_l3_dwxcorr/config.yaml \
        --snapshot "${ROOT}/results/siamrpnpp/checkpoints" || \
    python tools/test.py \
        --dataset LaSOT \
        --config experiments/siamrpn_r50_l3_dwxcorr/config.yaml
else
    echo "[SKIP] PySOT not available"
fi

echo "========== LightTrack on LaSOT =========="
cd "${REPOS}/LightTrack"
source venv/bin/activate

CKPT="${ROOT}/results/lighttrack/checkpoints/LightTrack.pth"
if [ ! -f "${CKPT}" ]; then
    echo "[WARN] LightTrack checkpoint not found at ${CKPT}"
    echo "  Download from Google Drive (see 05_download_weights.sh)"
fi

python tracking/test_lighttrack.py \
    --arch LightTrackM_Subnet \
    --resume "${CKPT}" \
    --dataset LaSOT \
    --path_name 'back_04502514044521042540+cls_211000022+reg_100000111_ops_32' \
    --stride 16

# Evaluate with PySOT toolkit bundled in LightTrack
python lib/eval_toolkit/bin/eval.py \
    --dataset_dir "${DATA}/lasot" \
    --dataset LaSOT \
    --tracker_result_dir "${ROOT}/results/lighttrack/tracking_results" \
    --trackers LightTrack \
    --num 4 || true

echo "Evaluation complete. Results under ${ROOT}/results/"
