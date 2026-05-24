#!/usr/bin/env python3
"""Build app/assets/sample_airplane.mp4 from LaSOT airplane-1."""
import glob
import os
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
seq = ROOT / "data/lasot/airplane/airplane-1/img"
out = ROOT / "app/assets/sample_airplane.mp4"
out.parent.mkdir(parents=True, exist_ok=True)

imgs = sorted(glob.glob(str(seq / "*.jpg")))[::4][:80]
if not imgs:
    raise SystemExit(f"No images under {seq}")

im0 = cv2.imread(imgs[0])
h, w = im0.shape[:2]
scale = min(1.0, 640 / w)
nw, nh = int(w * scale), int(h * scale)
writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 16.0, (nw, nh))
for p in imgs:
    im = cv2.imread(p)
    if scale < 1:
        im = cv2.resize(im, (nw, nh))
    writer.write(im)
writer.release()
print(f"Wrote {out} ({os.path.getsize(out) // 1024} KB, {len(imgs)} frames)")
