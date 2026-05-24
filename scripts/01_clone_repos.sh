#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/data/disk3/zyu_cv"
REPOS="${ROOT}/repos"
mkdir -p "${REPOS}"

clone_repo() {
    local name="$1"
    local url="$2"
    local dest="${REPOS}/${name}"

    if [ -d "${dest}/.git" ]; then
        echo "[OK] ${name} already cloned at ${dest}"
        return 0
    fi

    echo "[CLONE] ${name} from ${url}"
    for mirror in \
        "${url}" \
        "https://mirror.ghproxy.com/${url}" \
        "https://gitclone.com/github.com/${url#https://github.com/}"; do
        echo "  trying: ${mirror}"
        if git clone --depth 1 "${mirror}" "${dest}"; then
            echo "[OK] ${name} cloned"
            return 0
        fi
        rm -rf "${dest}"
    done

    echo "[FAIL] Could not clone ${name}. Retry manually later."
    return 1
}

# OSTrack & LightTrack may already exist
clone_repo "OSTrack" "https://github.com/botaoye/OSTrack.git" || true
clone_repo "LightTrack" "https://github.com/researchmm/LightTrack.git" || true
clone_repo "SiamRPNpp" "https://github.com/STVision/PySOT.git" || true

echo ""
echo "Repository status:"
for d in OSTrack LightTrack SiamRPNpp; do
    if [ -d "${REPOS}/${d}/.git" ]; then
        echo "  [OK] ${d}"
    else
        echo "  [MISSING] ${d}"
    fi
done

df -h "${ROOT}" || true
