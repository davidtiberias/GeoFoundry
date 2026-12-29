"""Matplotlib visual diagnostics: dataset contact sheets and prediction overlays."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List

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
    """Render a grid of generated samples with ground-truth point markers."""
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
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
        for pt in ann["geometry"]["points"]:
            ax.scatter([pt["x"]], [pt["y"]], c="lime", s=30, marker="+", linewidths=1.2)
        ax.set_title(entry["sample_id"], fontsize=8)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_prediction_diagnostic(
    image: np.ndarray,
    heatmap: np.ndarray,
    record: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Save a 3-panel visual diagnostic (input, raw heatmap, overlay) for one sample."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))

    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original Input")
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="hot", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Heatmap (conf={record['confidence']:.2f})")
    axes[1].axis("off")

    axes[2].imshow(image, cmap="gray", vmin=0, vmax=255)
    gt_x, gt_y = record["ground_truth"]
    pr_x, pr_y = record["prediction"]
    axes[2].scatter([gt_x], [gt_y], c="lime", s=60, marker="+", label="GT")
    axes[2].scatter([pr_x], [pr_y], c="red", s=50, marker="x", label="Pred")
    axes[2].legend(loc="upper right", fontsize=7)
    axes[2].set_title(f"{record['status']} (err={record['localization_error']:.2f}px)")
    axes[2].axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path
