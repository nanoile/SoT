#!/usr/bin/env bash
# Launch PyQt tracking GUI (uses conda env zys_q with CUDA + PyQt5)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHON="${PYTHON:-/home/xdu/anaconda3/envs/zys_q/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# PyQt5 platform plugins (do not use OpenCV-bundled Qt plugins)
PYQT_PLUGINS="$("$PYTHON" -c "import PyQt5, os; print(os.path.join(os.path.dirname(PyQt5.__file__), 'Qt5', 'plugins'))")"
export QT_QPA_PLATFORM_PLUGIN_PATH="${PYQT_PLUGINS}"
unset QT_PLUGIN_PATH
export OPENCV_GUI_BACKEND="${OPENCV_GUI_BACKEND:-GTK3}"

if [[ -z "${DISPLAY:-}" ]]; then
  echo "警告: DISPLAY 未设置。请在图形桌面运行，或 SSH 时加 -X/-Y，例如:"
  echo "  export DISPLAY=:0"
  echo "  bash scripts/run_tracker_gui.sh"
fi

cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" -m app.main
