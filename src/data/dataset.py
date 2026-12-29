"""PyTorch Dataset loader for GeoFoundry PNG + JSON ground-truth pairs."""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.geometry.point import Point2D, generate_gaussian_heatmap


class GeoPointDataset(Dataset):
    """Loads grayscale raster images and generates Gaussian target heatmaps on the fly."""

    def __init__(self, split_dir: Path, heatmap_sigma: float = 2.5) -> None:
        self.split_dir = Path(split_dir)
        self.heatmap_sigma = float(heatmap_sigma)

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
            img_arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0

        with ann_path.open("r", encoding="utf-8") as f:
            ann = json.load(f)

        width = int(ann["image_width"])
        height = int(ann["image_height"])
        points = [Point2D(x=p["x"], y=p["y"], id=p["id"]) for p in ann["geometry"]["points"]]
        heatmap = generate_gaussian_heatmap(points, width=width, height=height, sigma=self.heatmap_sigma)

        # Invert intensity so dark dots on white background become high-activation features [0, 1]
        # while also keeping raw normalized image available if needed.
        img_tensor = torch.from_numpy(1.0 - img_arr).unsqueeze(0)  # (1, H, W)
        target_tensor = torch.from_numpy(heatmap).unsqueeze(0)     # (1, H, W)

        gt_coords = torch.tensor([[pt.x, pt.y] for pt in points], dtype=torch.float32)
        return {
            "sample_id": entry["sample_id"],
            "image": img_tensor,
            "target_heatmap": target_tensor,
            "gt_points": gt_coords,
        }
