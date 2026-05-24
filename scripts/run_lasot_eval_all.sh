#!/usr/bin/env bash
# Evaluate OSTrack, LightTrack, PySOT (SiamRPN++) on available LaSOT sequences.
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
DATA="${ROOT}/data/lasot"
RESULTS="${ROOT}/results/lasot_eval"
PYTHON="${PYTHON:-/home/xdu/anaconda3/envs/zys_q/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

mkdir -p "${RESULTS}" "${ROOT}/logs"
source "${ROOT}/scripts/env.sh"

echo "=== Prepare LaSOT.json and symlinks ==="
"${PYTHON}" "${ROOT}/scripts/generate_lasot_json.py"
ln -sfn "${DATA}" "${ROOT}/repos/pysot/testing_dataset/LaSOT"
ln -sfn "${DATA}" "${ROOT}/repos/LightTrack/dataset/LaSOT"

# OSTrack: use all sequences present under data/lasot (same as PySOT/LightTrack)
"${PYTHON}" <<'PY'
import os
p = "/mnt/data/disk3/zyu_cv/repos/OSTrack/lib/test/evaluation/lasotdataset.py"
text = open(p).read()
marker = "def _scan_available_sequences(self):"
if marker in text:
    print("OSTrack lasot scan already patched")
else:
    scan_fn = '''
    def _scan_available_sequences(self):
        seqs = []
        if not os.path.isdir(self.base_path):
            return seqs
        for cat in sorted(os.listdir(self.base_path)):
            cat_path = os.path.join(self.base_path, cat)
            if not os.path.isdir(cat_path):
                continue
            for vid in sorted(os.listdir(cat_path)):
                gt = os.path.join(cat_path, vid, "groundtruth.txt")
                if os.path.isfile(gt):
                    seqs.append(vid)
        return seqs
'''
    start = text.index("    def _get_sequence_list(self):")
    end = text.index("\n    def __len__", start)
    new_get = '''    def _get_sequence_list(self):
        scanned = self._scan_available_sequences()
        if scanned:
            return scanned
        sequence_list = ['airplane-1']
        return sequence_list
'''
    text = text[:start] + scan_fn + new_get + text[end:]
    open(p, "w").write(text)
    print("Patched OSTrack lasotdataset.py to scan disk")
PY

echo "=== PySOT: download SiamRPN++ weights if missing ==="
PYSOT_MODEL="${ROOT}/repos/pysot/experiments/siamrpn_r50_l234_dwxcorr/model.pth"
if [ ! -f "${PYSOT_MODEL}" ]; then
  gdown "1Q4-1563iPwV6wSf_lBHDj5CPFiGSlEPG" -O "${PYSOT_MODEL}" || \
  "${PYTHON}" -m gdown "1Q4-1563iPwV6wSf_lBHDj5CPFiGSlEPG" -O "${PYSOT_MODEL}" || \
  echo "[WARN] Download model manually to ${PYSOT_MODEL}"
fi

echo "=== 1/3 OSTrack (vitb_384_mae_32x4_ep300) ==="
cd "${ROOT}/repos/OSTrack"
"${PYTHON}" tracking/test.py ostrack vitb_384_mae_32x4_ep300 \
  --dataset_name lasot --threads 8 --num_gpus 4 \
  2>&1 | tee "${RESULTS}/ostrack_test.log"

echo "=== 2/3 PySOT SiamRPN++ (r50) ==="
if [ -f "${PYSOT_MODEL}" ]; then
  cd "${ROOT}/repos/pysot"
  export PYTHONPATH="${ROOT}/repos/pysot:${PYTHONPATH:-}"
  "${PYTHON}" tools/test.py \
    --dataset LaSOT \
    --config experiments/siamrpn_r50_l234_dwxcorr/config.yaml \
    --snapshot "${PYSOT_MODEL}" \
    2>&1 | tee "${RESULTS}/pysot_test.log"
  mkdir -p "${RESULTS}/pysot"
  cp -r results/LaSOT/* "${RESULTS}/pysot/" 2>/dev/null || true
else
  echo "[SKIP] PySOT model not found"
fi

echo "=== 3/3 LightTrack-Mobile ==="
cd "${ROOT}/repos/LightTrack"
"${PYTHON}" tracking/test_lighttrack.py \
  --arch LightTrackM_Subnet \
  --resume "${ROOT}/repos/LightTrack/snapshot/LightTrackM/LightTrackM.pth" \
  --dataset LaSOT \
  --path_name 'back_04502514044521042540+cls_211000022+reg_100000111_ops_32' \
  --stride 16 \
  2>&1 | tee "${RESULTS}/lighttrack_test.log"

echo "=== Evaluate metrics (PySOT toolkit) ==="
for name in pysot; do
  if [ -d "${RESULTS}/${name}" ]; then
    cd "${ROOT}/repos/pysot"
    export PYTHONPATH="${ROOT}/repos/pysot:${PYTHONPATH:-}"
    "${PYTHON}" tools/eval.py \
      --tracker_path "${RESULTS}" \
      --dataset LaSOT \
      --num 4 \
      2>&1 | tee "${RESULTS}/${name}_metrics.log" || true
  fi
done

cd "${ROOT}/repos/OSTrack"
"${PYTHON}" tracking/analysis_results.py 2>&1 | tee "${RESULTS}/ostrack_analysis.log" || true

echo "Done. Results under ${RESULTS}/"
