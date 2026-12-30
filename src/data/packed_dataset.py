"""Single-file packed binary dataset format (packed.pt) for fast zero-seek epoch loading."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.data.feed_randomization import apply_randomized_feed
from src.data.v2_generator import load_annotation_unified
from src.geometry.line import LineSegment2D, generate_endpoint_heatmap, generate_line_mask_heatmap
from src.geometry.point import Point2D, generate_gaussian_heatmap


PACKED_FILENAME = "packed.pt"


def pack_split_directory(
    split_dir: Path,
    output_path: Optional[Path] = None,
    force: bool = False,
) -> Path:
    """Pack a split's PNG + JSON files into one contiguous uint8 tensor file (packed.pt).

    Never modifies or deletes raw images/annotations.
    """
    split_dir = Path(split_dir)
    out_path = Path(output_path) if output_path is not None else (split_dir / PACKED_FILENAME)
    if out_path.exists() and not force:
        return out_path

    manifest_path = split_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    entries: List[Dict[str, Any]] = manifest.get("samples", [])
    if not entries:
        raise ValueError(f"No samples in {manifest_path}")

    images_list: List[np.ndarray] = []
    sample_ids: List[str] = []
    config_ids: List[str] = []
    active_heads_list: List[List[str]] = []
    gt_points_list: List[torch.Tensor] = []
    gt_lines_list: List[torch.Tensor] = []
    relationships_list: List[List[Dict[str, Any]]] = []

    width = 0
    height = 0
    channels = 3

    for entry in entries:
        ann = load_annotation_unified(split_dir / entry["annotation"])
        img_meta = ann["image"]
        w = int(img_meta["width"])
        h = int(img_meta["height"])
        c = int(img_meta["channels"])
        if not images_list:
            width, height, channels = w, h, c
        elif (w, h, c) != (width, height, channels):
            raise ValueError(
                f"Inconsistent image shape in {entry['sample_id']}: {(w, h, c)} != {(width, height, channels)}"
            )

        with Image.open(split_dir / entry["image"]) as img:
            if c == 3:
                arr = np.asarray(img.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)
            else:
                arr = np.asarray(img.convert("L"), dtype=np.uint8)[None, :, :]
        images_list.append(arr)

        geom = ann["geometry"]
        pts = [
            [float(p["x"]), float(p["y"])]
            for p in geom.get("points", [])
            if p.get("kind", "explicit") == "explicit"
        ]
        lines = [
            [float(l["x1"]), float(l["y1"]), float(l["x2"]), float(l["y2"])]
            for l in geom.get("lines", [])
        ]

        sample_ids.append(str(entry["sample_id"]))
        config_ids.append(str(ann.get("config_id", "unknown")))
        active_heads_list.append(list(ann.get("targets", {}).get("active_heads", [])))
        gt_points_list.append(
            torch.tensor(pts, dtype=torch.float32) if pts else torch.zeros((0, 2), dtype=torch.float32)
        )
        gt_lines_list.append(
            torch.tensor(lines, dtype=torch.float32) if lines else torch.zeros((0, 4), dtype=torch.float32)
        )
        relationships_list.append(list(geom.get("relationships", [])))

    images_tensor = torch.from_numpy(np.stack(images_list, axis=0))  # uint8 (N, C, H, W)
    payload = {
        "schema_version": "packed_v1",
        "width": width,
        "height": height,
        "channels": channels,
        "images": images_tensor,
        "sample_ids": sample_ids,
        "config_ids": config_ids,
        "active_heads": active_heads_list,
        "gt_points": gt_points_list,
        "gt_lines": gt_lines_list,
        "relationships": relationships_list,
    }

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)
    return out_path


class PackedGeoV2Dataset(Dataset):
    """Loads an entire split from one packed.pt tensor in RAM with optional live randomization."""

    def __init__(
        self,
        packed_path: Path,
        in_channels: int = 3,
        point_sigma: float = 2.5,
        line_sigma: float = 1.5,
        endpoint_sigma: float = 2.0,
        randomize_feed: bool = False,
    ) -> None:
        self.packed_path = Path(packed_path)
        self.in_channels = int(in_channels)
        self.point_sigma = float(point_sigma)
        self.line_sigma = float(line_sigma)
        self.endpoint_sigma = float(endpoint_sigma)
        self.randomize_feed = bool(randomize_feed)

        data = torch.load(self.packed_path, map_location="cpu", weights_only=False)
        self.width = int(data["width"])
        self.height = int(data["height"])
        self.channels = int(data["channels"])
        self.images: torch.Tensor = data["images"]  # uint8 (N, C, H, W)
        self.sample_ids: List[str] = data["sample_ids"]
        self.config_ids: List[str] = data["config_ids"]
        self.active_heads: List[List[str]] = data["active_heads"]
        self.gt_points: List[torch.Tensor] = data["gt_points"]
        self.gt_lines: List[torch.Tensor] = data["gt_lines"]
        self.relationships: List[List[Dict[str, Any]]] = data["relationships"]

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        raw = self.images[idx].to(torch.float32) / 255.0
        # Match requested in_channels cleanly
        if self.in_channels == 3 and raw.shape[0] == 1:
            raw = raw.repeat(3, 1, 1)
        elif self.in_channels == 1 and raw.shape[0] == 3:
            raw = raw.mean(dim=0, keepdim=True)
        img_tensor = 1.0 - raw  # inverted: 0 = white bg, 1 = ink

        gt_pts = self.gt_points[idx]
        gt_lines = self.gt_lines[idx]

        if self.randomize_feed:
            img_tensor, gt_pts, gt_lines = apply_randomized_feed(img_tensor, gt_pts, gt_lines)

        pts = [Point2D(x=float(row[0]), y=float(row[1]), id=i) for i, row in enumerate(gt_pts.tolist())]
        lines = [
            LineSegment2D(x1=float(r[0]), y1=float(r[1]), x2=float(r[2]), y2=float(r[3]), id=f"l{i:03d}")
            for i, r in enumerate(gt_lines.tolist())
        ]

        point_hm = generate_gaussian_heatmap(pts, width=self.width, height=self.height, sigma=self.point_sigma)
        line_mask = generate_line_mask_heatmap(lines, width=self.width, height=self.height, sigma=self.line_sigma)
        endpoint_hm = generate_endpoint_heatmap(lines, width=self.width, height=self.height, sigma=self.endpoint_sigma)

        return {
            "sample_id": self.sample_ids[idx],
            "config_id": self.config_ids[idx],
            "image": img_tensor,
            "point_heatmap": torch.from_numpy(point_hm).unsqueeze(0),
            "line_mask": torch.from_numpy(line_mask).unsqueeze(0),
            "endpoint_heatmap": torch.from_numpy(endpoint_hm).unsqueeze(0),
            "active_heads": list(self.active_heads[idx]),
            "gt_points": gt_pts,
            "gt_lines": gt_lines,
            "relationships": self.relationships[idx],
        }
