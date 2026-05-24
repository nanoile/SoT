#!/usr/bin/env python3
"""
Generate LaSOT report figures from tracking .txt results:
  1. Success & Precision plots (AUC)
  2. Qualitative bbox comparisons
  3. Attribute radar chart
  4. Accuracy vs efficiency bubble chart
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path("/mnt/data/disk3/zyu_cv")
DATA = ROOT / "data" / "lasot"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"

# Official LaSOT 14 attributes (sequence-level labels when available)
ATTR_NAMES = [
    "CM", "ROT", "DEF", "FOC", "POC", "IV", "OV", "VC",
    "SV", "BC", "MB", "ARC", "LR", "FM",
]

TRACKERS = {
    "OSTrack": {
        "color": "#E74C3C",
        "paths": [
            RESULTS / "LaSOT" / "OSTrack",
            RESULTS / "ostrack" / "test" / "tracking_results" / "lasot" / "ostrack" / "vitb_384_mae_32x4_ep300",
            RESULTS / "ostrack" / "test" / "tracking_results" / "ostrack" / "vitb_384_mae_32x4_ep300",
            RESULTS / "ostrack" / "test" / "tracking_results" / "lasot" / "ostrack" / "vitb_384_mae_ce_32x4_ep300",
        ],
        "params_m": 92.1,
        "fps": 56.1,
    },
    "SiamRPN++": {
        "color": "#3498DB",
        "paths": [
            RESULTS / "LaSOT" / "SiamRPNpp",
            RESULTS / "LaSOT" / "model",
            ROOT / "repos" / "pysot" / "results" / "LaSOT" / "model",
        ],
        "params_m": 54.0,
        "fps": 35.0,
    },
    "LightTrack": {
        "color": "#F1C40F",
        "paths": [
            RESULTS / "LaSOT" / "LightTrack",
            ROOT / "repos" / "LightTrack" / "result" / "LaSOT" / "LightTrackM",
        ],
        "params_m": 7.0,
        "fps": 120.0,
    },
}

GT_COLOR = "#2ECC71"
QUAL_SEQS = ["airplane-9", "airplane-13", "airplane-15"]


def resolve_tracker_dir(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.is_dir() and any(p.glob("*.txt")):
            return p
    return None


def load_boxes(path: Path) -> np.ndarray:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace("\t", ",").split(",")
            rows.append([float(x) for x in parts[:4]])
    return np.array(rows, dtype=np.float64)


def overlap_ratio(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    gt = gt.copy()
    pred = pred.copy()
    iw = np.maximum(0, np.minimum(gt[:, 0] + gt[:, 2], pred[:, 0] + pred[:, 2]) - np.maximum(gt[:, 0], pred[:, 0]))
    ih = np.maximum(0, np.minimum(gt[:, 1] + gt[:, 3], pred[:, 1] + pred[:, 3]) - np.maximum(gt[:, 1], pred[:, 1]))
    inter = iw * ih
    union = gt[:, 2] * gt[:, 3] + pred[:, 2] * pred[:, 3] - inter + 1e-16
    return np.clip(inter / union, 0, 1)


def bb_center(bb: np.ndarray) -> np.ndarray:
    return np.stack([bb[:, 0] + (bb[:, 2] - 1) / 2, bb[:, 1] + (bb[:, 3] - 1) / 2], axis=1)


def discover_sequences() -> list[str]:
    seqs = []
    for gt in sorted(DATA.rglob("groundtruth.txt")):
        seqs.append(gt.parent.name)
    return seqs


def load_gt(seq: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cls = seq.split("-")[0]
    seq_dir = DATA / cls / seq
    gt = load_boxes(seq_dir / "groundtruth.txt")
    fo = np.loadtxt(seq_dir / "full_occlusion.txt", delimiter=",")
    oov = np.loadtxt(seq_dir / "out_of_view.txt", delimiter=",")
    if fo.ndim > 1:
        fo = fo[:, 0]
    if oov.ndim > 1:
        oov = oov[:, 0]
    absent = ((fo > 0) | (oov > 0)).astype(np.int8)
    return gt, absent, seq_dir


def infer_sequence_attributes(seq: str, gt: np.ndarray, absent: np.ndarray) -> list[str]:
    """Proxy attribute tags from GT when official sequence labels are unavailable."""
    attrs = []
    vis = absent == 0
    if not np.any(vis):
        return attrs

    bb = gt[vis]
    areas = bb[:, 2] * bb[:, 3]
    centers = bb_center(bb)
    disp = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    ar = bb[:, 2] / (bb[:, 3] + 1e-6)

    if np.any(absent > 0):
        attrs.append("FOC")
    if np.sum(absent) / len(absent) > 0.05:
        attrs.append("POC")
    if np.max(areas) / (np.min(areas[areas > 0]) + 1e-6) > 2.5:
        attrs.append("SV")
    if len(disp) and np.max(disp) > 25:
        attrs.append("FM")
    if np.mean(areas) < 800:
        attrs.append("LR")
    if np.std(ar) / (np.mean(ar) + 1e-6) > 0.35:
        attrs.append("ARC")
    if np.std(bb[:, 2:].reshape(-1)) / (np.mean(bb[:, 2:].reshape(-1)) + 1e-6) > 0.4:
        attrs.append("DEF")
    if len(disp) and np.std(disp) > 8:
        attrs.append("CM")
    if len(disp) and np.mean(disp) > 6:
        attrs.append("MB")
    return sorted(set(attrs))


def load_official_attributes() -> dict[str, list[str]]:
    p = DATA / "lasot_sequence_attributes.json"
    if p.is_file():
        return json.loads(p.read_text())
    return {}


def sequence_success_precision(gt: np.ndarray, pred: np.ndarray, absent: np.ndarray, n_frame: int):
    n = min(len(gt), len(pred), n_frame)
    gt, pred, absent = gt[:n], pred[:n], absent[:n]
    thresholds_overlap = np.arange(0, 1.05, 0.05)
    thresholds_err = np.arange(0, 51, 1)

    iou = np.ones(n) * (-1)
    mask = np.sum(gt[:, 2:] > 0, axis=1) == 2
    if np.any(mask):
        iou[mask] = overlap_ratio(gt[mask], pred[mask])

    success = np.array([np.sum(iou > t) / float(n) for t in thresholds_overlap])

    gt_c = bb_center(gt)
    pred_c = bb_center(pred)
    dist = np.ones(n) * (-1)
    cmask = np.sum(gt_c > 0, axis=1) == 2
    if np.any(cmask):
        dist[cmask] = np.linalg.norm(gt_c[cmask] - pred_c[cmask], axis=1)
    precision = np.array([np.sum(dist <= t) / float(n) for t in thresholds_err])
    return success, precision, iou


def evaluate_all(trackers: dict[str, Path], sequences: list[str]):
    all_success = {k: [] for k in trackers}
    all_precision = {k: [] for k in trackers}
    per_seq = {k: {} for k in trackers}
    attr_success = {k: {a: [] for a in ATTR_NAMES} for k in trackers}
    official_attrs = load_official_attributes()

    for seq in sequences:
        gt, absent, _ = load_gt(seq)
        n_frame = len(gt)
        seq_attrs = official_attrs.get(seq)
        if not seq_attrs:
            seq_attrs = infer_sequence_attributes(seq, gt, absent)

        for name, tdir in trackers.items():
            pred_path = tdir / f"{seq}.txt"
            if not pred_path.is_file():
                print(f"[WARN] missing {name}: {pred_path}")
                continue
            pred = load_boxes(pred_path)
            success, precision, iou = sequence_success_precision(gt, pred, absent, n_frame)
            all_success[name].append(success)
            all_precision[name].append(precision)
            per_seq[name][seq] = {
                "auc": float(np.mean(success)),
                "prec20": float(precision[20]),
                "mean_iou": float(np.nanmean(iou[iou >= 0])),
            }
            for attr in seq_attrs:
                if attr in attr_success[name]:
                    attr_success[name][attr].append(success)

    curves = {}
    summary = {}
    for name in trackers:
        if not all_success[name]:
            continue
        succ = np.mean(np.stack(all_success[name], axis=0), axis=0)
        prec = np.mean(np.stack(all_precision[name], axis=0), axis=0)
        curves[name] = {"success": succ.tolist(), "precision": prec.tolist()}
        summary[name] = {
            "AUC": round(float(np.mean(succ)), 3),
            "Precision@20px": round(float(prec[20]), 3),
            "num_sequences": len(all_success[name]),
            "per_sequence": per_seq[name],
            "attribute_auc": {
                a: round(float(np.mean(v)), 3) if v else None
                for a, v in attr_success[name].items()
            },
        }
    return curves, summary


def plot_success_precision(curves: dict, summary: dict, out_dir: Path):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    x_succ = np.arange(0, 1.05, 0.05)
    x_prec = np.arange(0, 51, 1)

    ax = axes[0]
    for name, c in curves.items():
        auc = summary[name]["AUC"]
        ax.plot(x_succ, c["success"], color=TRACKERS[name]["color"], lw=2.2,
                label=f"{name} [{auc:.3f}]")
    ax.set_xlabel("Overlap Threshold")
    ax.set_ylabel("Success Rate")
    ax.set_title("Success Plot (LaSOT)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower left", frameon=True)

    ax = axes[1]
    for name, c in curves.items():
        p20 = summary[name]["Precision@20px"]
        ax.plot(x_prec, c["precision"], color=TRACKERS[name]["color"], lw=2.2,
                label=f"{name} [@20px={p20:.3f}]")
    ax.set_xlabel("Location Error Threshold (pixels)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision Plot (LaSOT)")
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"success_precision.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def pick_qualitative_sequences(summary: dict, sequences: list[str], k: int = 3) -> list[str]:
    """Pick sequences with large tracker disagreement or low average performance."""
    scores = {}
    for seq in sequences:
        vals = []
        for name in summary:
            ps = summary[name].get("per_sequence", {}).get(seq)
            if ps:
                vals.append(ps["auc"])
        if len(vals) >= 2:
            scores[seq] = np.std(vals) + (1 - np.mean(vals))
    ranked = sorted(scores, key=scores.get, reverse=True)
    picks = ranked[:k]
    for s in QUAL_SEQS:
        if s in sequences and s not in picks:
            picks.append(s)
    return picks[: max(k, len(QUAL_SEQS))]


def draw_rect(ax, bb, color, lw=2, ls="-"):
    x, y, w, h = bb
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=lw, linestyle=ls))


def plot_qualitative(trackers: dict[str, Path], sequences: list[str], out_dir: Path):
    try:
        import cv2
    except ImportError:
        print("[SKIP] qualitative: opencv not available")
        return

    qual_dir = out_dir / "qualitative"
    qual_dir.mkdir(parents=True, exist_ok=True)

    for seq in sequences:
        gt, _, seq_dir = load_gt(seq)
        img_dir = seq_dir / "img"
        n = len(gt)
        frame_ids = np.linspace(0, n - 1, 5, dtype=int)

        fig, axes = plt.subplots(1, len(frame_ids), figsize=(3.2 * len(frame_ids), 3.5))
        if len(frame_ids) == 1:
            axes = [axes]

        for ax, fid in zip(axes, frame_ids):
            img_path = img_dir / f"{fid + 1:08d}.jpg"
            img = cv2.imread(str(img_path))
            if img is None:
                ax.set_visible(False)
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img)
            draw_rect(ax, gt[fid], GT_COLOR, lw=2.5)
            for name, tdir in trackers.items():
                pred_path = tdir / f"{seq}.txt"
                if pred_path.is_file():
                    pred = load_boxes(pred_path)
                    if fid < len(pred):
                        draw_rect(ax, pred[fid], TRACKERS[name]["color"], lw=2)
            ax.set_title(f"#{fid + 1:04d}", fontsize=10)
            ax.axis("off")

        handles = [
            plt.Line2D([0], [0], color=GT_COLOR, lw=2.5, label="GT"),
        ]
        for name in trackers:
            handles.append(plt.Line2D([0], [0], color=TRACKERS[name]["color"], lw=2, label=name))
        fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=9, frameon=True)
        fig.suptitle(seq, fontsize=12, y=1.02)
        fig.tight_layout()
        fig.savefig(qual_dir / f"{seq}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def plot_radar(summary: dict, out_dir: Path):
    labels = ATTR_NAMES
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for name, s in summary.items():
        vals = []
        for a in labels:
            v = s.get("attribute_auc", {}).get(a)
            vals.append(v if v is not None else 0.0)
        vals += vals[:1]
        ax.plot(angles, vals, color=TRACKERS[name]["color"], lw=2, label=name)
        ax.fill(angles, vals, color=TRACKERS[name]["color"], alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("Attribute-based Success AUC (LaSOT subset)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"attribute_radar.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(summary: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, s in summary.items():
        meta = TRACKERS[name]
        auc = s["AUC"]
        fps = meta["fps"]
        params = meta["params_m"]
        ax.scatter(fps, auc, s=params * 8, color=meta["color"], alpha=0.65,
                   edgecolors="black", linewidth=0.8, label=name)
        ax.annotate(name, (fps, auc), textcoords="offset points", xytext=(8, 6), fontsize=10)

    ax.axvline(30, color="gray", ls="--", lw=1, alpha=0.7)
    ax.text(31, ax.get_ylim()[0] + 0.02, "Real-time (30 FPS)", color="gray", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("FPS (log scale, single RTX 3090)")
    ax.set_ylabel("Success AUC")
    ax.set_title("Accuracy vs Efficiency Trade-off")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"tradeoff_bubble.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def update_profile_fps():
    prof = RESULTS / "profile" / "ostrack_profile.txt"
    if prof.is_file():
        for line in prof.read_text().splitlines():
            if "FPS is" in line:
                TRACKERS["OSTrack"]["fps"] = float(line.split("FPS is")[-1].replace("fps", "").strip())
            if "overall params is" in line:
                TRACKERS["OSTrack"]["params_m"] = float(line.split("overall params is")[-1].replace("M", "").strip())


def main():
    update_profile_fps()
    FIGURES.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)

    sequences = discover_sequences()
    if not sequences:
        raise SystemExit(f"No LaSOT sequences under {DATA}")

    trackers = {}
    for name, meta in TRACKERS.items():
        tdir = resolve_tracker_dir(meta["paths"])
        if tdir:
            trackers[name] = tdir
            print(f"Found {name} results -> {tdir}")
        else:
            print(f"[WARN] No results for {name}")

    if len(trackers) < 1:
        raise SystemExit("No tracker results found. Run inference first.")

    curves, summary = evaluate_all(trackers, sequences)
    if not summary:
        raise SystemExit("Evaluation produced no metrics.")

    meta = {
        "dataset": str(DATA),
        "num_sequences": len(sequences),
        "sequences": sequences,
        "note": "Subset evaluation; full LaSOT Protocol-II uses 280 test sequences.",
        "trackers": summary,
    }
    (METRICS / "lasot_summary.json").write_text(json.dumps(meta, indent=2))
    (METRICS / "lasot_curves.json").write_text(json.dumps(curves, indent=2))

    plot_success_precision(curves, summary, FIGURES)
    qual_seqs = pick_qualitative_sequences(summary, sequences)
    plot_qualitative(trackers, qual_seqs, FIGURES)
    plot_radar(summary, FIGURES)
    plot_tradeoff(summary, FIGURES)

    print("\n=== LaSOT Metrics ===")
    for name, s in summary.items():
        print(f"  {name}: AUC={s['AUC']:.3f}, Prec@20={s['Precision@20px']:.3f} ({s['num_sequences']} seq)")
    print(f"\nFigures saved to {FIGURES}")


if __name__ == "__main__":
    main()
