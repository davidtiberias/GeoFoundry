"""Automated dataset quality control and integrity validator."""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

from PIL import Image

from src.geometry.point import Point2D, points_within_bounds


CountSpec = Union[int, Tuple[int, int]]


def validate_sample(
    image: Image.Image,
    annotation: Dict[str, Any],
    expected_count: CountSpec = 1,
) -> List[str]:
    """Validate a single generated image and annotation pair. Returns list of errors."""
    errors: List[str] = []
    expected_w = int(annotation["image_width"])
    expected_h = int(annotation["image_height"])
    expected_c = int(annotation.get("image_channels", 1))
    expected_mode = "RGB" if expected_c == 3 else "L"

    if image.size != (expected_w, expected_h):
        errors.append(f"Image size {image.size} != expected {(expected_w, expected_h)}")
    if image.mode != expected_mode:
        errors.append(f"Image mode {image.mode} != '{expected_mode}'")

    pts_raw = annotation.get("geometry", {}).get("points", [])
    n_pts = len(pts_raw)
    if isinstance(expected_count, tuple):
        min_c, max_c = expected_count
        if not (min_c <= n_pts <= max_c):
            errors.append(f"Point count {n_pts} outside [{min_c}, {max_c}]")
    elif n_pts != expected_count:
        errors.append(f"Point count {n_pts} != expected {expected_count}")

    points = [Point2D(x=p["x"], y=p["y"], id=p["id"]) for p in pts_raw]
    if not points_within_bounds(points, expected_w, expected_h, margin=0.0):
        errors.append("One or more points fall outside image bounds")

    return errors


def validate_split_directory(split_dir: Path, expected_count: CountSpec = 1) -> Dict[str, Any]:
    """Validate an entire generated dataset split directory against its manifest."""
    manifest_path = split_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in {split_dir}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    total = len(manifest["samples"])
    failures: List[Dict[str, Any]] = []

    for entry in manifest["samples"]:
        img_path = split_dir / entry["image"]
        ann_path = split_dir / entry["annotation"]

        if not img_path.exists() or not ann_path.exists():
            failures.append({"sample_id": entry["sample_id"], "error": "Missing image or annotation file"})
            continue

        with ann_path.open("r", encoding="utf-8") as f:
            ann = json.load(f)

        with Image.open(img_path) as img:
            errs = validate_sample(img, ann, expected_count=expected_count)
            if errs:
                failures.append({"sample_id": entry["sample_id"], "error": "; ".join(errs)})

    return {
        "split_dir": str(split_dir),
        "total_samples": total,
        "valid_samples": total - len(failures),
        "failed_samples": len(failures),
        "passed": len(failures) == 0 and total > 0,
        "failures": failures[:20],
    }
