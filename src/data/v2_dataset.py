"""PyTorch Dataset loader for GeoFoundry v2 (and v1 backward-compatible) annotations."""

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.data.feed_randomization import apply_randomized_feed
from src.data.v2_generator import load_annotation_unified
from src.geometry.line import (
    LineSegment2D,
    generate_endpoint_heatmap,
    generate_line_mask_heatmap,
)
from src.geometry.point import Point2D, generate_gaussian_heatmap


class GeoV2Dataset(Dataset):
    """Loads v2 (or v1) raster + annotation pairs for point and/or line supervision."""

    def __init__(
        self,
        split_dir: Path,
        in_channels: int = 3,
        point_sigma: float = 2.5,
        line_sigma: float = 1.5,
        endpoint_sigma: float = 2.0,
        randomize_feed: bool = False,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.in_channels = int(in_channels)
        self.point_sigma = float(point_sigma)
        self.line_sigma = float(line_sigma)
        self.endpoint_sigma = float(endpoint_sigma)
        self.randomize_feed = bool(randomize_feed)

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
        ann = load_annotation_unified(self.split_dir / entry["annotation"])

        with Image.open(img_path) as img:
            if self.in_channels == 3:
                arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
                img_tensor = torch.from_numpy(1.0 - arr).permute(2, 0, 1)
            else:
                arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
                img_tensor = torch.from_numpy(1.0 - arr).unsqueeze(0)

        w = int(ann["image"]["width"])
        h = int(ann["image"]["height"])
        geom = ann["geometry"]

        raw_pts = [
            [float(p["x"]), float(p["y"])]
            for p in geom.get("points", [])
            if p.get("kind", "explicit") == "explicit"
        ]
        raw_lines = [
            [float(l["x1"]), float(l["y1"]), float(l["x2"]), float(l["y2"])]
            for l in geom.get("lines", [])
        ]

        gt_pts = torch.tensor(raw_pts, dtype=torch.float32) if raw_pts else torch.zeros((0, 2), dtype=torch.float32)
        gt_lines = torch.tensor(raw_lines, dtype=torch.float32) if raw_lines else torch.zeros((0, 4), dtype=torch.float32)

        if self.randomize_feed:
            img_tensor, gt_pts, gt_lines = apply_randomized_feed(img_tensor, gt_pts, gt_lines)

        pts = [Point2D(x=float(row[0]), y=float(row[1]), id=i) for i, row in enumerate(gt_pts.tolist())]
        lines = [
            LineSegment2D(x1=float(r[0]), y1=float(r[1]), x2=float(r[2]), y2=float(r[3]), id=f"l{i:03d}")
            for i, r in enumerate(gt_lines.tolist())
        ]

        point_hm = generate_gaussian_heatmap(pts, width=w, height=h, sigma=self.point_sigma)
        line_mask = generate_line_mask_heatmap(lines, width=w, height=h, sigma=self.line_sigma)
        endpoint_hm = generate_endpoint_heatmap(lines, width=w, height=h, sigma=self.endpoint_sigma)

        return {
            "sample_id": entry["sample_id"],
            "config_id": ann.get("config_id", "unknown"),
            "image": img_tensor,
            "point_heatmap": torch.from_numpy(point_hm).unsqueeze(0),
            "line_mask": torch.from_numpy(line_mask).unsqueeze(0),
            "endpoint_heatmap": torch.from_numpy(endpoint_hm).unsqueeze(0),
            "active_heads": list(ann.get("targets", {}).get("active_heads", [])),
            "gt_points": gt_pts,
            "gt_lines": gt_lines,
            "relationships": geom.get("relationships", []),
        }


def collate_geov2_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-count points, lines, and relationships alongside fixed tensors."""
    return {
        "sample_id": [item["sample_id"] for item in batch],
        "config_id": [item["config_id"] for item in batch],
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "point_heatmap": torch.stack([item["point_heatmap"] for item in batch], dim=0),
        "line_mask": torch.stack([item["line_mask"] for item in batch], dim=0),
        "endpoint_heatmap": torch.stack([item["endpoint_heatmap"] for item in batch], dim=0),
        "active_heads": [item["active_heads"] for item in batch],
        "gt_points": [item["gt_points"] for item in batch],
        "gt_lines": [item["gt_lines"] for item in batch],
        "relationships": [item["relationships"] for item in batch],
    }
