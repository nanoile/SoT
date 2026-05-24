#!/usr/bin/env bash
# zyu_cv 单目标视频跟踪 Gradio（端口 7861，勿与 7860 其他项目混淆）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHON="${PYTHON:-/home/xdu/anaconda3/envs/zys_q/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TRACKER_WEB_HOST="${TRACKER_WEB_HOST:-127.0.0.1}"
export TRACKER_WEB_PORT="${TRACKER_WEB_PORT:-7861}"

cd "$ROOT"
echo "=============================================="
echo " 单目标视频跟踪 (NOT 文本描框)"
echo " 地址: http://127.0.0.1:${TRACKER_WEB_PORT}"
echo " Cursor → Ports → ${TRACKER_WEB_PORT} → 浏览器打开"
echo ""
echo " 若页面写「输入物体名称」→ 你连的是 7860 别的项目"
echo "=============================================="
exec "$PYTHON" -m app.gradio_ui
