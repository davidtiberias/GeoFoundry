"""PyTorch Dataset loader for GeoFoundry PNG + JSON ground-truth pairs."""

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.data.v2_generator import load_annotation_unified
from src.geometry.point import Point2D, generate_gaussian_heatmap


class GeoPointDataset(Dataset):
    """Loads grayscale or RGB raster images and generates Gaussian target heatmaps."""

    def __init__(self, split_dir: Path, heatmap_sigma: float = 2.5, in_channels: int = 1) -> None:
        self.split_dir = Path(split_dir)
        self.heatmap_sigma = float(heatmap_sigma)
        self.in_channels = int(in_channels)

        manifest_path = self.split_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found at {manifest_path}")

        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.entries: List[Dict[str, Any]] = manifest["samples"]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        entry = self.entries[idx]
        img_path = self.split_dir / entry["image"]
        ann_path = self.split_dir / entry["annotation"]

        with Image.open(img_path) as img:
            if self.in_channels == 3:
                arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0  # (H, W, 3)
                img_tensor = torch.from_numpy(1.0 - arr).permute(2, 0, 1)       # (3, H, W)
            else:
                arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0    # (H, W)
                img_tensor = torch.from_numpy(1.0 - arr).unsqueeze(0)           # (1, H, W)

        ann = load_annotation_unified(ann_path)
        width = int(ann["image"]["width"])
        height = int(ann["image"]["height"])
        points = [
            Point2D(x=float(p["x"]), y=float(p["y"]), id=idx_i)
            for idx_i, p in enumerate(ann["geometry"]["points"])
        ]
        heatmap = generate_gaussian_heatmap(points, width=width, height=height, sigma=self.heatmap_sigma)

        target_tensor = torch.from_numpy(heatmap).unsqueeze(0)  # (1, H, W)
        gt_coords = (
            torch.tensor([[pt.x, pt.y] for pt in points], dtype=torch.float32)
            if points
            else torch.zeros((0, 2), dtype=torch.float32)
        )
        return {
            "sample_id": entry["sample_id"],
            "image": img_tensor,
            "target_heatmap": target_tensor,
            "gt_points": gt_coords,
        }


def collate_geopoint_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-length gt_points alongside fixed-size image/heatmap tensors.

    Accepts either ``target_heatmap`` (GeoPointDataset) or ``point_heatmap`` (PackedGeoV2Dataset).
    """
    return {
        "sample_id": [item["sample_id"] for item in batch],
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "target_heatmap": torch.stack(
            [item["target_heatmap"] if "target_heatmap" in item else item["point_heatmap"] for item in batch],
            dim=0,
        ),
        "gt_points": [item["gt_points"] for item in batch],
    }
