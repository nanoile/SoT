#!/usr/bin/env bash
# Install dependencies into each repo's isolated venv.
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
REPOS="${ROOT}/repos"
TORCH_INDEX="https://download.pytorch.org/whl/cu121"

install_ostrack() {
    local dir="${REPOS}/OSTrack"
    [ -d "${dir}" ] || return 0
    local venv="${dir}/venv/bin"
    echo "=== Installing OSTrack deps ==="
    "${venv}/pip" install --upgrade pip setuptools wheel
    "${venv}/pip" install torch==2.2.2 torchvision==0.17.2 --index-url "${TORCH_INDEX}"
    "${venv}/pip" install \
        PyYAML easydict opencv-python pandas tqdm pycocotools jpeg4py \
        tensorboard tikzplotlib colorama lmdb scipy visdom tensorboardX \
        wandb timm thop setuptools==59.5.0
}

install_lighttrack() {
    local dir="${REPOS}/LightTrack"
    [ -d "${dir}" ] || return 0
    local venv="${dir}/venv/bin"
    echo "=== Installing LightTrack deps ==="
    "${venv}/pip" install --upgrade pip setuptools wheel
    # LightTrack: use CUDA 12.1 compatible torch (Python 3.12)
    "${venv}/pip" install torch==2.2.2 torchvision==0.17.2 --index-url "${TORCH_INDEX}"
    "${venv}/pip" install \
        lmdb pandas opencv-python cython==0.29.21 scikit-image \
        'pillow<7.0.0' scipy shapely easydict jpeg4py numba \
        yacs tensorboardX colorama matplotlib==3.0.2 thop
    if [ -d "${dir}/lib/eval_toolkit" ]; then
        (cd "${dir}/lib/eval_toolkit/pysot/utils" && "${venv}/python" setup.py build_ext --inplace) || true
    fi
}

install_siamrpnpp() {
    local dir="${REPOS}/SiamRPNpp"
    [ -d "${dir}" ] || return 0
    local venv="${dir}/venv/bin"
    echo "=== Installing PySOT (SiamRPN++) deps ==="
    "${venv}/pip" install --upgrade pip setuptools wheel
    "${venv}/pip" install torch==2.2.2 torchvision==0.17.2 --index-url "${TORCH_INDEX}"
    "${venv}/pip" install \
        PyYAML yacs opencv-python tqdm tensorboard tensorboardX \
        pycocotools matplotlib Cython scipy shapely easydict jpeg4py thop
    if [ -f "${dir}/requirements.txt" ]; then
        "${venv}/pip" install -r "${dir}/requirements.txt" || true
    fi
    if [ -d "${dir}/toolkit" ]; then
        (cd "${dir}/toolkit" && "${venv}/pip" install -r requirements.txt) || true
    fi
}

install_ostrack
install_lighttrack
install_siamrpnpp

echo "All dependencies installed."
