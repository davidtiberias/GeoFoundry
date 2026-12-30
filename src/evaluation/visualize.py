"""Matplotlib visual diagnostics: dataset contact sheets and prediction overlays."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def save_contact_sheet(
    split_dir: Path,
    output_path: Path,
    max_samples: int = 25,
) -> Path:
    """Render a grid of generated samples with ground-truth point/line markers."""
    manifest_path = split_dir / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    entries = manifest["samples"][:max_samples]
    n = len(entries)
    if n == 0:
        raise ValueError(f"No samples found in {split_dir}")

    cols = min(5, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    axes_arr = np.atleast_1d(axes).ravel()

    for ax in axes_arr:
        ax.axis("off")

    for idx, entry in enumerate(entries):
        img_path = split_dir / entry["image"]
        ann_path = split_dir / entry["annotation"]
        with Image.open(img_path) as img:
            arr = np.asarray(img)
        with ann_path.open("r", encoding="utf-8") as f:
            ann = json.load(f)

        ax = axes_arr[idx]
        ax.imshow(arr, cmap=None if arr.ndim == 3 else "gray", vmin=0, vmax=255)
        for ln in ann.get("geometry", {}).get("lines", []):
            ax.plot([ln["x1"], ln["x2"]], [ln["y1"], ln["y2"]], color="cyan", linestyle="--", linewidth=0.9)
        for pt in ann.get("geometry", {}).get("points", []):
            ax.scatter([pt["x"]], [pt["y"]], c="lime", s=30, marker="+", linewidths=1.2)
        ax.set_title(entry["sample_id"], fontsize=8)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _normalize_points_list(val: Any) -> List[List[float]]:
    if not val:
        return []
    if isinstance(val[0], (int, float)):
        return [[float(val[0]), float(val[1])]]
    return [[float(p[0]), float(p[1])] for p in val]


def save_prediction_diagnostic(
    image: np.ndarray,
    heatmap: np.ndarray,
    record: Dict[str, Any],
    output_path: Path,
    line_mask: Optional[np.ndarray] = None,
    gt_lines: Optional[np.ndarray] = None,
    endpoint_heatmap: Optional[np.ndarray] = None,
) -> Path:
    """Save a visual diagnostic handling grayscale/RGB, 0/1/multi points, and optional lines."""
    n_panels = 4 if line_mask is not None else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(3.4 * n_panels, 3.4))
    cmap = None if image.ndim == 3 else "gray"

    axes[0].imshow(image, cmap=cmap, vmin=0, vmax=255)
    axes[0].set_title("Original Input", fontsize=9)
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="hot", vmin=0.0, vmax=1.0)
    conf_val = record.get("confidence", float(heatmap.max()) if heatmap.size else 0.0)
    axes[1].set_title(f"Point Heatmap (conf={conf_val:.2f})", fontsize=9)
    axes[1].axis("off")

    if line_mask is not None:
        axes[2].imshow(line_mask, cmap="hot", vmin=0.0, vmax=1.0)
        iou_str = f" iou={record['iou']:.2f}" if "iou" in record else ""
        axes[2].set_title(f"Line Mask (max={float(line_mask.max()):.2f}{iou_str})", fontsize=9)
        axes[2].axis("off")
        ov_ax = axes[3]
    else:
        ov_ax = axes[2]

    ov_ax.imshow(image, cmap=cmap, vmin=0, vmax=255)
    if line_mask is not None:
        ov_ax.imshow(line_mask, cmap="Reds", alpha=0.45, vmin=0.0, vmax=1.0)
    if gt_lines is not None and len(gt_lines) > 0:
        for seg in gt_lines:
            ov_ax.plot([seg[0], seg[2]], [seg[1], seg[3]], color="cyan", linestyle="--", linewidth=0.9)

    gt_pts = _normalize_points_list(record.get("ground_truth"))
    pr_pts = _normalize_points_list(record.get("prediction"))
    if gt_pts:
        ov_ax.scatter([p[0] for p in gt_pts], [p[1] for p in gt_pts], c="lime", s=55, marker="+", label="GT")
    if pr_pts:
        ov_ax.scatter([p[0] for p in pr_pts], [p[1] for p in pr_pts], c="red", s=45, marker="x", label="Pred")
    if endpoint_heatmap is not None and float(endpoint_heatmap.max()) >= 0.35:
        from src.geometry.point import extract_multi_peaks
        eps = extract_multi_peaks(endpoint_heatmap, threshold=0.35, min_distance=5, max_peaks=60)
        if eps:
            ov_ax.scatter([e[0] for e in eps], [e[1] for e in eps], c="orange", s=24, marker="D", label="EP")

    if gt_pts or pr_pts:
        ov_ax.legend(loc="upper right", fontsize=7)

    err = record.get("localization_error")
    err_str = f" err={err:.2f}px" if isinstance(err, (int, float)) else ""
    ov_ax.set_title(f"{record.get('status', 'DONE')}{err_str}", fontsize=9)
    ov_ax.axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path
