"""Immutable JSON ground-truth annotation and manifest writers."""

import json
from pathlib import Path
from typing import Any, Dict, List

from src.data.geometry_factory import GeneratedSampleSpec


def build_annotation(
    spec: GeneratedSampleSpec,
    relative_image_path: str,
    rendering_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Create the universal schema ground-truth annotation dictionary."""
    annotated_points = []
    for pt, rad, col in zip(spec.points, spec.point_radii, spec.foreground_values):
        entry = pt.to_dict()
        entry["radius"] = round(float(rad), 4)
        entry["color"] = list(col) if isinstance(col, (list, tuple)) else [int(col), int(col), int(col)]
        annotated_points.append(entry)

    return {
        "sample_id": spec.sample_id,
        "stage": spec.stage,
        "image": relative_image_path,
        "image_width": spec.width,
        "image_height": spec.height,
        "image_channels": spec.channels,
        "geometry": {
            "type": spec.geometry_type,
            "points": annotated_points,
            "edges": [],
            "curves": [],
        },
        "rendering": {
            "resolution": [spec.width, spec.height],
            "channels": spec.channels,
            "point_radii": [float(r) for r in spec.point_radii],
            "foreground_values": [list(v) if isinstance(v, (list, tuple)) else int(v) for v in spec.foreground_values],
            "background": list(spec.background_value)
            if isinstance(spec.background_value, (list, tuple))
            else spec.background_value,
            "supersampling": int(rendering_cfg.get("supersampling", 1)),
        },
        "seed": spec.seed,
    }


def save_annotation(annotation: Dict[str, Any], path: Path) -> None:
    """Write a single sample annotation JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(annotation, f, indent=2)


def save_manifest(
    split_dir: Path,
    dataset_name: str,
    stage: int,
    split: str,
    entries: List[Dict[str, Any]],
) -> Path:
    """Write split manifest.json indexing all generated samples."""
    manifest = {
        "dataset_name": dataset_name,
        "stage": stage,
        "split": split,
        "count": len(entries),
        "samples": entries,
    }
    manifest_path = split_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path
