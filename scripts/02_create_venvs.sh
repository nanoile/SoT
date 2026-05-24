#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
REPOS="${ROOT}/repos"

PY="${PYTHON:-python3.10}"
if ! command -v "${PY}" &>/dev/null; then
    echo "python3.10 not found, falling back to python3"
    PY="python3"
fi

create_venv() {
    local repo="$1"
    local dir="${REPOS}/${repo}"
    if [ ! -d "${dir}" ]; then
        echo "[SKIP] ${repo}: directory not found"
        return 0
    fi
  if [ -x "${dir}/venv/bin/python" ]; then
        echo "[OK] ${repo}/venv already exists"
        return 0
    fi
    echo "[VENV] Creating ${dir}/venv with ${PY}"
    "${PY}" -m venv "${dir}/venv"
    "${dir}/venv/bin/python" --version
}

create_venv "OSTrack"
create_venv "LightTrack"
create_venv "SiamRPNpp"

echo "Virtual environments ready."
