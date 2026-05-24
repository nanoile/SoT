#!/usr/bin/env python3
"""Download GOT-10k and LaSOT into /mnt/data/disk3/zyu_cv/data."""

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path("/mnt/data/disk3/zyu_cv")
DATA = ROOT / "data"
DL = DATA / "downloads"
LOG = ROOT / "logs"


def log(msg: str):
    print(msg, flush=True)
    LOG.mkdir(parents=True, exist_ok=True)
    with open(LOG / "download_datasets.log", "a") as f:
        f.write(msg + "\n")


def download_got10k():
    from huggingface_hub import hf_hub_download

    target = DATA / "got10k"
    if (target / "train" / "list.txt").exists():
        log("[OK] GOT-10k already present")
        return

    DL.mkdir(parents=True, exist_ok=True)
    archive = DL / "got10k.tar.gz"
    if not archive.exists() or archive.stat().st_size < 60_000_000_000:
        log("[DOWNLOAD] GOT-10k (~69 GB) from HuggingFace xche32/got10k ...")
        path = hf_hub_download(
            repo_id="xche32/got10k",
            filename="got10k.tar.gz",
            repo_type="dataset",
            local_dir=str(DL),
            resume_download=True,
        )
        archive = Path(path)
        log(f"[OK] GOT-10k archive: {archive}")

    extract_dir = DL / "got10k_extract"
    extract_dir.mkdir(parents=True, exist_ok=True)
    marker = extract_dir / ".extracted"
    if not marker.exists():
        log("[EXTRACT] GOT-10k tar.gz (this may take a while)...")
        subprocess.run(
            ["tar", "-xzf", str(archive), "-C", str(extract_dir)],
            check=True,
        )
        marker.touch()

    # Normalize layout -> data/got10k/{train,val,test}
    candidates = list(extract_dir.rglob("list.txt"))
    train_list = [p for p in candidates if p.parent.name == "train"]
    if not train_list:
        raise RuntimeError("Could not find GOT-10k train/list.txt after extraction")

    got_root = train_list[0].parent.parent
    if target.exists() or target.is_symlink():
        if target.is_symlink():
            target.unlink()
        elif target.is_dir() and not any(target.iterdir()):
            target.rmdir()
    if not target.exists():
        target.symlink_to(got_root.resolve())
    log(f"[OK] GOT-10k linked: {target} -> {got_root}")


def download_lasot():
    from huggingface_hub import snapshot_download

    target = DATA / "lasot"
    if (target / "airplane").exists() or (target / "testing_set.txt").exists():
        log("[OK] LaSOT already present")
        return

    raw = DL / "lasot_hf"
    log("[DOWNLOAD] LaSOT category zips from HuggingFace l-lt/LaSOT (~227 GB)...")
    snapshot_download(
        repo_id="l-lt/LaSOT",
        repo_type="dataset",
        local_dir=str(raw),
        resume_download=True,
        max_workers=4,
    )

    target.mkdir(parents=True, exist_ok=True)
    for zf in sorted(raw.glob("*.zip")):
        cat = zf.stem
        out = target / cat
        marker = out / ".unzipped"
        if marker.exists():
            continue
        log(f"[UNZIP] {zf.name} -> {out}")
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zf, "r") as z:
            z.extractall(out)
        marker.touch()

    for txt in ("testing_set.txt", "training_set.txt"):
        src = raw / txt
        if src.exists():
            shutil.copy2(src, target / txt)

    log(f"[OK] LaSOT ready at {target}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["got10k", "lasot", "all"], default="all")
    args = parser.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("got10k", "all"):
        download_got10k()
    if args.dataset in ("lasot", "all"):
        download_lasot()

    log("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"[ERROR] {e}")
        raise
