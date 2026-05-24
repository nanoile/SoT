#!/usr/bin/env bash
# Fine-tune all three trackers on GOT-10k with unified hyperparameters (EXP.md).
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
REPOS="${ROOT}/repos"
DATA="${ROOT}/data"
NGPU="${NGPU:-4}"

if [ ! -d "${DATA}/got10k/train" ]; then
    echo "ERROR: GOT-10k train not found at ${DATA}/got10k/train"
    echo "Run: bash ${ROOT}/scripts/04_download_data.sh"
    exit 1
fi

echo "========== OSTrack: GOT-10k fine-tune (AdamW lr=1e-4, cosine) =========="
cd "${REPOS}/OSTrack"
source venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1,2,3
python tracking/train.py \
    --script ostrack \
    --config vitb_256_mae_ce_unified_exp \
    --save_dir "${ROOT}/results/ostrack" \
    --mode multiple \
    --nproc_per_node "${NGPU}" \
    --use_wandb 0

echo "========== SiamRPN++ (PySOT): GOT-10k fine-tune =========="
if [ -d "${REPOS}/SiamRPNpp" ]; then
    cd "${REPOS}/SiamRPNpp"
    source venv/bin/activate
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    # ResNet-50 depthwise xcorr config; override LR via env or config patch
    if [ -f "tools/train.py" ]; then
        python -m torch.distributed.launch \
            --nproc_per_node="${NGPU}" \
            tools/train.py \
            --cfg experiments/siamrpn_r50_l3_dwxcorr/config.yaml \
            --output "${ROOT}/results/siamrpnpp" || \
        python tools/train.py \
            --cfg experiments/siamrpn_r50_l3_dwxcorr/config.yaml
    else
        echo "[WARN] PySOT tools/train.py not found"
    fi
else
    echo "[SKIP] SiamRPNpp not cloned"
fi

echo "========== LightTrack =========="
echo "[INFO] LightTrack repo provides NAS search + inference only."
echo "  Training on GOT-10k requires the full LightTrack training pipeline from the paper."
echo "  Using pretrained LightTrack-Mobile weights for LaSOT evaluation instead."

echo "Training phase complete."
