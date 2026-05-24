#!/usr/bin/env python3
"""Generate LaSOT.json for PySOT / LightTrack from data/lasot layout."""

import json
import os
from pathlib import Path

LASOT_ROOT = Path("/mnt/data/disk3/zyu_cv/data/lasot")


def build_meta():
    meta = {}
    for cat_dir in sorted(LASOT_ROOT.iterdir()):
        if not cat_dir.is_dir() or cat_dir.name.startswith("."):
            continue
        for vid_dir in sorted(cat_dir.iterdir()):
            if not vid_dir.is_dir():
                continue
            img_dir = vid_dir / "img"
            gt_path = vid_dir / "groundtruth.txt"
            if not img_dir.is_dir() or not gt_path.is_file():
                continue
            name = vid_dir.name
            imgs = sorted(f.name for f in img_dir.glob("*.jpg"))
            gt = []
            with open(gt_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    gt.append(list(map(float, line.split(","))))
            if not imgs or not gt:
                continue
            n = min(len(imgs), len(gt))
            rel = f"{cat_dir.name}/{name}"
            img_names = [f"{rel}/img/{im}" for im in imgs[:n]]
            absent = [0] * n
            occ = vid_dir / "full_occlusion.txt"
            if occ.is_file():
                with open(occ) as f:
                    for i, line in enumerate(f.readlines()[:n]):
                        val = line.strip().split(",")[0]
                        absent[i] = int(float(val)) if val else 0
            meta[name] = {
                "video_dir": rel,
                "init_rect": gt[0],
                "img_names": img_names,
                "gt_rect": gt[:n],
                "attr": [],
                "absent": absent,
            }
    return meta


def main():
    meta = build_meta()
    if not meta:
        raise SystemExit(f"No sequences under {LASOT_ROOT}")
    out_paths = [
        Path("/mnt/data/disk3/zyu_cv/data/lasot/LaSOT.json"),
        Path("/mnt/data/disk3/zyu_cv/repos/LightTrack/dataset/LaSOT.json"),
    ]
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(meta, f)
        print(f"Wrote {len(meta)} sequences -> {p}")


if __name__ == "__main__":
    main()
