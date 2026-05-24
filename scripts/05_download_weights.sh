#!/usr/bin/env bash
# Download pretrained weights for evaluation (and as init for fine-tuning).
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
REPOS="${ROOT}/repos"
mkdir -p "${REPOS}/OSTrack/pretrained_models"
mkdir -p "${ROOT}/results/ostrack/checkpoints"
mkdir -p "${ROOT}/results/siamrpnpp/checkpoints"
mkdir -p "${ROOT}/results/lighttrack/checkpoints"

download() {
    local url="$1"
    local dest="$2"
    if [ -f "${dest}" ]; then
        echo "[OK] $(basename "${dest}") exists"
        return 0
    fi
    echo "[DOWNLOAD] ${url}"
    wget -c -O "${dest}" "${url}" || curl -L -o "${dest}" "${url}" || {
        echo "[WARN] Failed to download $(basename "${dest}")"
        return 1
    }
}

# OSTrack: MAE ViT-Base pretrain
download \
    "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth" \
    "${REPOS}/OSTrack/pretrained_models/mae_pretrain_vit_base.pth"

# OSTrack: official GOT-10k trained checkpoint (for LaSOT eval baseline)
# Google Drive IDs from OSTrack README - use gdown if available
if command -v gdown &>/dev/null; then
    echo "Downloading OSTrack checkpoint via gdown..."
    gdown --folder "https://drive.google.com/drive/folders/1PS4inLS8bWNCecpYZ0W2fE5-A04DvTcd" \
        -O "${ROOT}/results/ostrack/checkpoints/" || true
else
    echo "[INFO] Install gdown for auto-download: pip install gdown"
    echo "  Manual: download OSTrack weights from"
    echo "  https://drive.google.com/drive/folders/1PS4inLS8bWNCecpYZ0W2fE5-A04DvTcd"
    echo "  Place under: ${ROOT}/results/ostrack/checkpoints/train/ostrack/"
fi

# PySOT SiamRPN++ ResNet-50 weights
if [ -d "${REPOS}/SiamRPNpp" ]; then
    mkdir -p "${REPOS}/SiamRPNpp/pretrained_models"
    # PySOT provides model zoo on Google Drive / Baidu
    echo "[INFO] SiamRPN++ weights: download from PySOT model zoo"
    echo "  https://github.com/STVision/PySOT/blob/master/MODEL_ZOO.md"
    echo "  Place siamrpnpp_alexnet.pth or siamrpn_r50.pth under:"
    echo "  ${REPOS}/SiamRPNpp/pretrained_models/"
fi

# LightTrack-Mobile weights
echo "[INFO] LightTrack weights from Google Drive:"
echo "  https://drive.google.com/drive/folders/1HXhdJO3yhQYw3O7nGUOXHu2S20Bs8CfI"
echo "  Place checkpoint under: ${ROOT}/results/lighttrack/checkpoints/"

echo "Weight download step finished."
