#!/usr/bin/env bash
# Measure Params, FLOPs (thop), and FPS on a single RTX 3090.
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
REPOS="${ROOT}/repos"
OUT="${ROOT}/results/profile"
source "${ROOT}/scripts/env.sh"
mkdir -p "${OUT}"

export CUDA_VISIBLE_DEVICES=0

echo "========== OSTrack profile =========="
cd "${REPOS}/OSTrack"
"${PYTHON}" tracking/profile_model.py \
    --script ostrack \
    --config vitb_256_mae_ce_unified_exp \
    2>&1 | tee "${OUT}/ostrack_profile.txt"

echo "========== LightTrack profile =========="
cd "${REPOS}/LightTrack"
source venv/bin/activate
python tracking/FLOPs_Params.py 2>&1 | tee "${OUT}/lighttrack_flops.txt"
python tracking/Speed.py 2>&1 | tee "${OUT}/lighttrack_speed.txt"

echo "========== SiamRPN++ profile =========="
if [ -d "${REPOS}/SiamRPNpp" ]; then
    cd "${REPOS}/SiamRPNpp"
    source venv/bin/activate
    python - <<'PY' 2>&1 | tee "${OUT}/siamrpnpp_profile.txt"
import torch
from thop import profile, clever_format

try:
    from pysot.core.config import cfg
    from pysot.models.model_builder import ModelBuilder
    cfg.merge_from_file('experiments/siamrpn_r50_l3_dwxcorr/config.yaml')
    cfg.CUDA = True
    model = ModelBuilder().cuda().eval()
    z = torch.randn(1, 3, 127, 127).cuda()
    x = torch.randn(1, 3, 255, 255).cuda()
    macs, params = profile(model, inputs=(z, x), verbose=False)
    macs, params = clever_format([macs, params], "%.3f")
    print(f"Params: {params}, FLOPs: {macs}")
    import time
    with torch.no_grad():
        for _ in range(50):
            model(z, x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(500):
            model(z, x)
        torch.cuda.synchronize()
        fps = 500 / (time.time() - t0)
        print(f"FPS: {fps:.2f}")
except Exception as e:
    print(f"Profile failed: {e}")
    print("Ensure PySOT is cloned and config exists.")
PY
else
    echo "[SKIP] SiamRPNpp not cloned" | tee "${OUT}/siamrpnpp_profile.txt"
fi

echo "Profile results saved to ${OUT}/"
