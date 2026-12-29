"""Automated hard-gate validator for GeoFoundry Dataset Specification v2."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from src.data.v2_generator import color_contrast
from src.geometry.line import (
    LineSegment2D,
    classify_line_line_relationship,
    classify_point_line_relationship,
    line_within_bounds,
    segment_to_segment_distance,
)
from src.geometry.point import Point2D, points_within_bounds


def _count_in_range(value: int, count_cfg: Any) -> bool:
    if isinstance(count_cfg, dict):
        return int(count_cfg["min"]) <= value <= int(count_cfg["max"])
    return value == int(count_cfg)


def validate_sample_v2(
    image: Image.Image,
    annotation: Dict[str, Any],
    cfg: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Validate one v2 sample against all Section 8.1 hard gates."""
    errors: List[str] = []

    if str(annotation.get("schema_version")) != "2.0":
        errors.append(f"Expected schema_version '2.0', got {annotation.get('schema_version')!r}")

    img_meta = annotation.get("image", {})
    w = int(img_meta["width"])
    h = int(img_meta["height"])
    c = int(img_meta["channels"])
    expected_mode = "RGB" if c == 3 else "L"
    if image.size != (w, h):
        errors.append(f"Image size {image.size} != expected {(w, h)}")
    if image.mode != expected_mode:
        errors.append(f"Image mode {image.mode} != expected '{expected_mode}'")

    geom = annotation.get("geometry", {})
    pts = geom.get("points", [])
    lines = geom.get("lines", [])
    rels = geom.get("relationships", [])
    targets = annotation.get("targets", {})

    if targets.get("point_count") != len(pts):
        errors.append(f"targets.point_count={targets.get('point_count')} != len(points)={len(pts)}")
    if targets.get("line_count") != len(lines):
        errors.append(f"targets.line_count={targets.get('line_count')} != len(lines)={len(lines)}")

    bg_raw = annotation.get("rendering", {}).get("background_color", [255, 255, 255])
    bg_rgb = (int(bg_raw[0]), int(bg_raw[1]), int(bg_raw[2]))

    min_pt_contrast = 0.0
    min_ln_contrast = 0.0
    min_line_len = 1e-3
    contact_tol = 0.5
    near_gap_range: Tuple[float, float] = (2.0, 6.0)
    allowed_rels: Optional[List[str]] = None

    if cfg is not None:
        pts_cfg = cfg["geometry"].get("points", {})
        lines_cfg = cfg["geometry"].get("lines", {})
        rel_cfg = cfg["geometry"].get("relationships", {})
        if pts_cfg.get("enabled", False) and not _count_in_range(len(pts), pts_cfg.get("count", 0)):
            errors.append(f"Point count {len(pts)} outside configured range {pts_cfg.get('count')}")
        if not pts_cfg.get("enabled", False) and len(pts) != 0:
            errors.append(f"Points disabled in config but found {len(pts)}")
        if lines_cfg.get("enabled", False) and not _count_in_range(len(lines), lines_cfg.get("count", 0)):
            errors.append(f"Line count {len(lines)} outside configured range {lines_cfg.get('count')}")
        if not lines_cfg.get("enabled", False) and len(lines) != 0:
            errors.append(f"Lines disabled in config but found {len(lines)}")
        if lines_cfg.get("enabled", False):
            min_line_len = float(lines_cfg.get("length", {}).get("min", 1.0)) * 0.9
        min_pt_contrast = float(cfg["rendering"].get("points_appearance", {}).get("min_contrast", 0.0))
        min_ln_contrast = float(cfg["rendering"].get("lines_appearance", {}).get("min_contrast", 0.0))
        contact_tol = float(rel_cfg.get("contact_tolerance", 0.5))
        nr = rel_cfg.get("near_gap_range", [2.0, 6.0])
        near_gap_range = (float(nr[0]), float(nr[1]))
        allowed_rels = [str(r) for r in rel_cfg.get("allowed", [])]

    seen_ids = set()
    primitive_ids = set()
    point_map: Dict[str, Dict[str, Any]] = {}
    line_map: Dict[str, Dict[str, Any]] = {}

    for p in pts:
        pid = p["id"]
        if pid in seen_ids:
            errors.append(f"Duplicate primitive ID: {pid}")
        seen_ids.add(pid)
        primitive_ids.add(pid)
        point_map[pid] = p

        pt2d = Point2D(x=float(p["x"]), y=float(p["y"]), id=0)
        if not points_within_bounds([pt2d], w, h, margin=0.0):
            errors.append(f"Point {pid} out of bounds: ({p['x']}, {p['y']})")
        if float(p.get("opacity", 1.0)) <= 0.0:
            errors.append(f"Point {pid} has non-positive opacity")
        col = (int(p["color"][0]), int(p["color"][1]), int(p["color"][2]))
        if min_pt_contrast > 0.0 and color_contrast(col, bg_rgb) < min_pt_contrast:
            errors.append(f"Point {pid} fails min_contrast ({min_pt_contrast})")

    for l in lines:
        lid = l["id"]
        if lid in seen_ids:
            errors.append(f"Duplicate primitive ID: {lid}")
        seen_ids.add(lid)
        primitive_ids.add(lid)
        line_map[lid] = l

        seg = LineSegment2D(x1=float(l["x1"]), y1=float(l["y1"]), x2=float(l["x2"]), y2=float(l["y2"]), id=lid)
        if not line_within_bounds(seg, w, h, margin=0.0):
            errors.append(f"Line {lid} out of bounds")
        if seg.length < min_line_len:
            errors.append(f"Line {lid} degenerate/too short: {seg.length:.4f} < {min_line_len:.4f}")
        if abs(float(l["length"]) - seg.length) > 1e-2:
            errors.append(f"Line {lid} length mismatch: {l['length']} vs {seg.length:.4f}")
        ang = float(l["angle_deg"])
        if not (0.0 <= ang < 180.0):
            errors.append(f"Line {lid} angle out of [0, 180): {ang}")
        ang_diff = abs(ang - seg.angle_deg)
        ang_diff = min(ang_diff, 180.0 - ang_diff)
        if ang_diff > 1e-2:
            errors.append(f"Line {lid} angle mismatch: {ang} vs {seg.angle_deg:.4f}")
        if float(l.get("opacity", 1.0)) <= 0.0:
            errors.append(f"Line {lid} has non-positive opacity")
        col = (int(l["color"][0]), int(l["color"][1]), int(l["color"][2]))
        if min_ln_contrast > 0.0 and color_contrast(col, bg_rgb) < min_ln_contrast:
            errors.append(f"Line {lid} fails min_contrast ({min_ln_contrast})")

    for r in rels:
        rid = r["id"]
        if rid in seen_ids:
            errors.append(f"Duplicate relationship ID: {rid}")
        seen_ids.add(rid)

        src_id, tgt_id = r["source_id"], r["target_id"]
        if src_id not in primitive_ids or tgt_id not in primitive_ids:
            errors.append(f"Relationship {rid} references unknown IDs: {src_id}, {tgt_id}")
            continue

        rtype = r["type"]
        if allowed_rels and allowed_rels == ["independent"] and rtype != "independent":
            errors.append(f"Unexpected non-independent relationship {rid} ({rtype}) under independent-only config")

        # Re-verify mathematical predicate for point-line and line-line
        if src_id in point_map and tgt_id in line_map:
            p, l = point_map[src_id], line_map[tgt_id]
            check = classify_point_line_relationship(
                Point2D(x=p["x"], y=p["y"], id=0),
                LineSegment2D(x1=l["x1"], y1=l["y1"], x2=l["x2"], y2=l["y2"], id=l["id"]),
                pt_radius=float(p["radius"]),
                line_thickness=float(l["thickness"]),
                contact_tol=contact_tol,
                near_gap_range=near_gap_range,
            )
            if check["type"] != rtype:
                errors.append(f"Relationship {rid} type mismatch: declared {rtype}, computed {check['type']}")
        elif src_id in line_map and tgt_id in line_map:
            la, lb = line_map[src_id], line_map[tgt_id]
            check = classify_line_line_relationship(
                LineSegment2D(x1=la["x1"], y1=la["y1"], x2=la["x2"], y2=la["y2"], id=la["id"]),
                LineSegment2D(x1=lb["x1"], y1=lb["y1"], x2=lb["x2"], y2=lb["y2"], id=lb["id"]),
                thick_a=float(la["thickness"]),
                thick_b=float(lb["thickness"]),
                contact_tol=contact_tol,
                near_gap_range=near_gap_range,
            )
            if check["type"] != rtype:
                errors.append(f"Relationship {rid} type mismatch: declared {rtype}, computed {check['type']}")

    return errors


def validate_split_v2(split_dir: Path, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validate an entire v2 split directory against Section 8.2 hard gates."""
    manifest_path = split_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in {split_dir}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    samples = manifest.get("samples", [])
    failures: List[Dict[str, Any]] = []
    seen_seeds = set()

    if manifest.get("count") != len(samples):
        failures.append({"sample_id": "__manifest__", "error": "manifest.count != len(samples)"})

    for entry in samples:
        img_path = split_dir / entry["image"]
        ann_path = split_dir / entry["annotation"]
        if not img_path.exists() or not ann_path.exists():
            failures.append({"sample_id": entry["sample_id"], "error": "Missing image or annotation file"})
            continue

        with ann_path.open("r", encoding="utf-8") as f:
            ann = json.load(f)

        seed = int(ann.get("seed", -1))
        if seed in seen_seeds:
            failures.append({"sample_id": entry["sample_id"], "error": f"Duplicate seed in split: {seed}"})
        seen_seeds.add(seed)

        with Image.open(img_path) as img:
            errs = validate_sample_v2(img, ann, cfg=cfg)
            if errs:
                failures.append({"sample_id": entry["sample_id"], "error": "; ".join(errs)})

    return {
        "split_dir": str(split_dir),
        "total_samples": len(samples),
        "valid_samples": len(samples) - len(failures),
        "failed_samples": len(failures),
        "unique_seeds": len(seen_seeds),
        "passed": len(failures) == 0 and len(samples) > 0,
        "failures": failures[:20],
    }


def check_seed_disjointness(split_dirs: Dict[str, Path]) -> List[str]:
    """Verify zero seed overlap across training, validation, and testing splits."""
    errors: List[str] = []
    split_seeds: Dict[str, set] = {}

    for split_name, sdir in split_dirs.items():
        manifest_path = Path(sdir) / "manifest.json"
        if not manifest_path.exists():
            continue
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        seeds = set()
        for entry in manifest.get("samples", []):
            with (Path(sdir) / entry["annotation"]).open("r", encoding="utf-8") as af:
                seeds.add(int(json.load(af)["seed"]))
        split_seeds[split_name] = seeds

    names = list(split_seeds.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_seeds[names[i]] & split_seeds[names[j]]
            if overlap:
                errors.append(
                    f"Seed collision between {names[i]} and {names[j]}: {len(overlap)} overlapping seeds"
                )
    return errors
