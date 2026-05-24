#!/usr/bin/env python3
"""Verify GOT-10k / LaSOT bbox format is [x, y, w, h] and report dataset stats."""

import argparse
import os
from pathlib import Path


def read_bbox_file(path: Path):
    boxes = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) != 4:
                parts = line.split()
            if len(parts) != 4:
                continue
            boxes.append(tuple(float(x) for x in parts))
    return boxes


def verify_sequence(seq_dir: Path, name: str = "groundtruth.txt"):
    gt = seq_dir / name
    if not gt.exists():
        gt = seq_dir / "groundtruth_rect.txt"
    if not gt.exists():
        return None
    boxes = read_bbox_file(gt)
    if not boxes:
        return {"path": str(gt), "frames": 0, "valid": False}
    bad = sum(1 for x, y, w, h in boxes if w <= 0 or h <= 0)
    return {
        "path": str(gt),
        "frames": len(boxes),
        "invalid_boxes": bad,
        "valid": bad == 0,
        "sample": boxes[0],
    }


def scan_got10k(root: Path):
    train = root / "got10k" / "train"
    if not train.is_dir():
        print("[GOT-10k] train/ not found")
        return
    list_file = train / "list.txt"
    seqs = []
    if list_file.exists():
        with open(list_file) as f:
            seqs = [line.strip() for line in f if line.strip()]
    else:
        seqs = sorted(d.name for d in train.iterdir() if d.is_dir())
    ok = 0
    for s in seqs[:5]:
        info = verify_sequence(train / s)
        if info and info["valid"]:
            ok += 1
        print(f"  {s}: {info}")
    print(f"[GOT-10k] {len(seqs)} sequences, sample check {ok}/5 valid")


def scan_lasot(root: Path):
    lasot = root / "lasot"
    if not lasot.is_dir():
        print("[LaSOT] not found")
        return
    categories = sorted(d.name for d in lasot.iterdir() if d.is_dir())
    total = 0
    for cat in categories[:3]:
        videos = sorted(d.name for d in (lasot / cat).iterdir() if d.is_dir())
        total += len(videos)
        if videos:
            info = verify_sequence(lasot / cat / videos[0])
            print(f"  {cat}/{videos[0]}: {info}")
    print(f"[LaSOT] {len(categories)} categories (sampled first 3)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="/mnt/data/disk3/zyu_cv/data")
    args = parser.parse_args()
    root = Path(args.data_dir)
    print(f"Scanning {root}")
    scan_got10k(root)
    scan_lasot(root)


if __name__ == "__main__":
    main()
