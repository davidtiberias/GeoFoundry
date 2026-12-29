"""PyTorch Dataset loader for GeoFoundry v2 (and v1 backward-compatible) annotations."""

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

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
    ) -> None:
        self.split_dir = Path(split_dir)
        self.in_channels = int(in_channels)
        self.point_sigma = float(point_sigma)
        self.line_sigma = float(line_sigma)
        self.endpoint_sigma = float(endpoint_sigma)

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

        pts = [
            Point2D(x=float(p["x"]), y=float(p["y"]), id=i)
            for i, p in enumerate(geom.get("points", []))
            if p.get("kind", "explicit") == "explicit"
        ]
        lines = [
            LineSegment2D(
                x1=float(l["x1"]),
                y1=float(l["y1"]),
                x2=float(l["x2"]),
                y2=float(l["y2"]),
                id=str(l["id"]),
            )
            for l in geom.get("lines", [])
        ]

        point_hm = generate_gaussian_heatmap(pts, width=w, height=h, sigma=self.point_sigma)
        line_mask = generate_line_mask_heatmap(lines, width=w, height=h, sigma=self.line_sigma)
        endpoint_hm = generate_endpoint_heatmap(lines, width=w, height=h, sigma=self.endpoint_sigma)

        gt_pts = torch.tensor([[p.x, p.y] for p in pts], dtype=torch.float32) if pts else torch.zeros((0, 2), dtype=torch.float32)
        gt_lines = (
            torch.tensor([[l.x1, l.y1, l.x2, l.y2] for l in lines], dtype=torch.float32)
            if lines
            else torch.zeros((0, 4), dtype=torch.float32)
        )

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
