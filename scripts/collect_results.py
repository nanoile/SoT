#!/usr/bin/env python3
"""Aggregate LaSOT Success/Precision and efficiency metrics into EXP.md table."""

import json
import re
from pathlib import Path

ROOT = Path("/mnt/data/disk3/zyu_cv")
RESULTS = ROOT / "results"
PROFILE = RESULTS / "profile"


def parse_profile(path: Path):
    if not path.exists():
        return {}
    text = path.read_text()
    out = {}
    m = re.search(r"overall params is\s+([\d.]+[KMG]?)", text)
    if m:
        out["params"] = m.group(1)
    m = re.search(r"overall macs is\s+([\d.]+[KMG]?)", text)
    if m:
        out["flops"] = m.group(1)
    m = re.search(r"FPS is\s+([\d.]+)", text)
    if m:
        out["fps"] = float(m.group(1))
    m = re.search(r"speed:\s+([\d.]+)\s+FPS", text)
    if m:
        out["fps"] = float(m.group(1))
    return out


def main():
    rows = []

    # OSTrack
    o = parse_profile(PROFILE / "ostrack_profile.txt")
    rows.append({
        "name": "OSTrack (ViT-Base)",
        "success": "TBD",
        "precision": "TBD",
        "params": o.get("params", "TBD"),
        "flops": o.get("flops", "TBD"),
        "fps": o.get("fps", "TBD"),
    })

    # LightTrack
    lt = parse_profile(PROFILE / "lighttrack_flops.txt")
    lt_speed = parse_profile(PROFILE / "lighttrack_speed.txt")
    lt.update(lt_speed)
    rows.append({
        "name": "LightTrack (NAS-Mobile)",
        "success": "TBD",
        "precision": "TBD",
        "params": lt.get("params", "TBD"),
        "flops": lt.get("flops", "TBD"),
        "fps": lt.get("fps", "TBD"),
    })

    # SiamRPN++
    sr = parse_profile(PROFILE / "siamrpnpp_profile.txt")
    rows.append({
        "name": "SiamRPN++ (ResNet-50)",
        "success": "TBD",
        "precision": "TBD",
        "params": sr.get("params", "TBD"),
        "flops": sr.get("flops", "TBD"),
        "fps": sr.get("fps", "TBD"),
    })

    out_path = RESULTS / "evaluation_table.md"
    lines = [
        "# Tracking Comparison Results (EXP.md)",
        "",
        "| Algorithm | Success (AUC) | Precision | Params | FLOPs | FPS |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        fps = r["fps"]
        fps_str = f"~{fps:.0f}" if isinstance(fps, float) else str(fps)
        lines.append(
            f"| **{r['name']}** | {r['success']} | {r['precision']} | "
            f"{r['params']} | {r['flops']} | {fps_str} |"
        )

    lines += [
        "",
        "> Run `bash scripts/run_eval_all.sh` after LaSOT evaluation to fill Success/Precision.",
        "> Expected reference values are in EXP.md section IV.",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    (RESULTS / "evaluation_table.json").write_text(json.dumps(rows, indent=2))
    print(out_path.read_text())


if __name__ == "__main__":
    main()
