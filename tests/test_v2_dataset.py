"""Comprehensive tests for GeoFoundry Dataset Specification v2 (D01-D08, R0-R4, Multi-Head)."""

import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from scripts.generate_dataset_v2 import generate_split_v2, save_v2_contact_sheet
from src.data.v2_dataset import GeoV2Dataset, collate_geov2_batch
from src.data.v2_generator import (
    build_annotation_v2,
    generate_sample_spec_v2,
    load_annotation_unified,
)
from src.data.v2_renderer import apply_degradation_v2, render_sample_v2
from src.data.v2_validator import (
    check_seed_disjointness,
    validate_sample_v2,
    validate_split_v2,
)
from src.evaluation.line_metrics import (
    compute_dice,
    compute_mask_iou,
    evaluate_line_mask_batch,
    summarize_line_metrics,
)
from src.geometry.line import (
    LineSegment2D,
    classify_line_line_relationship,
    classify_point_line_relationship,
    generate_endpoint_heatmap,
    generate_line_mask_heatmap,
    segment_intersection,
)
from src.geometry.point import Point2D
from src.models.multi_head_detector import MultiHeadGeoDetector
from src.utils.config import load_config


def test_geocore_line_has_no_torch_and_predicates_work():
    import src.geometry.line as line_mod

    assert "torch" not in line_mod.__dict__

    seg_a = LineSegment2D(20.0, 64.0, 108.0, 64.0, id="l000")
    assert seg_a.length == pytest.approx(88.0)
    assert seg_a.angle_deg == pytest.approx(0.0)

    # R1 endpoint contact
    r1 = classify_point_line_relationship(Point2D(20.1, 64.0), seg_a, pt_radius=2.0, line_thickness=2.0)
    assert r1["type"] == "endpoint_contact"
    assert r1["meta"]["endpoint"] == "start"

    # R4 interior overlap
    r4 = classify_point_line_relationship(Point2D(64.0, 64.1), seg_a, pt_radius=2.0, line_thickness=2.0)
    assert r4["type"] == "overlap"

    # R3 near contact
    r3 = classify_point_line_relationship(Point2D(64.0, 70.0), seg_a, pt_radius=1.0, line_thickness=2.0, near_gap_range=(2.0, 6.0))
    assert r3["type"] == "near_contact"

    # R0 independent
    r0 = classify_point_line_relationship(Point2D(64.0, 100.0), seg_a, pt_radius=1.0, line_thickness=2.0)
    assert r0["type"] == "independent"

    # R2 line-line intersection
    seg_b = LineSegment2D(64.0, 20.0, 64.0, 108.0, id="l001")
    inter = segment_intersection(seg_a, seg_b)
    assert inter is not None
    assert inter[0] == pytest.approx(64.0)
    assert inter[1] == pytest.approx(64.0)
    r2 = classify_line_line_relationship(seg_a, seg_b)
    assert r2["type"] == "intersection"

    # Masks & endpoint heatmaps
    lm = generate_line_mask_heatmap([seg_a], 128, 128, sigma=1.5)
    em = generate_endpoint_heatmap([seg_a], 128, 128, sigma=2.0)
    assert lm.shape == (128, 128) and float(lm[64, 64]) == pytest.approx(1.0, abs=1e-4)
    assert em.shape == (128, 128) and float(em[64, 20]) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("config_id", ["D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08", "D09", "D10"])
def test_all_eight_v2_configs_generate_validate_and_stay_deterministic(config_id: str, tmp_path: Path):
    cfg = load_config(f"configs/v2/{config_id}.yaml")
    split_dirs = {}
    for split_name in ("training", "validation", "testing"):
        sdir = generate_split_v2(cfg, split_name=split_name, root_dir=tmp_path, limit=3)
        report = validate_split_v2(sdir, cfg=cfg)
        assert report["passed"] is True, f"{config_id}/{split_name} failed: {report}"
        assert (sdir / "split_summary.json").exists()
        split_dirs[split_name] = sdir

    assert check_seed_disjointness(split_dirs) == []

    # Determinism check on first training sample
    seed_base = int(cfg["splits"]["training"]["seed_base"])
    spec_a = generate_sample_spec_v2("det_000", cfg, "training", seed_base)
    spec_b = generate_sample_spec_v2("det_000", cfg, "training", seed_base)
    assert build_annotation_v2(spec_a, "images/det_000.png") == build_annotation_v2(spec_b, "images/det_000.png")
    img_a = np.asarray(render_sample_v2(spec_a))
    img_b = np.asarray(render_sample_v2(spec_b))
    assert np.array_equal(img_a, img_b)


def test_v2_relationships_rgb_appearance_and_degradation_preserve_mode(tmp_path: Path):
    cfg = copy.deepcopy(load_config("configs/v2/D05.yaml"))
    cfg["geometry"]["relationships"]["allowed"] = ["endpoint_contact", "overlap", "near_contact"]
    cfg["rendering"]["points_appearance"] = {
        "color_mode": "rgb",
        "min": 0,
        "max": 220,
        "opacity": {"min": 0.5, "max": 1.0},
        "min_contrast": 40,
    }
    cfg["rendering"]["lines_appearance"] = {
        "color_mode": "palette",
        "values": [[200, 30, 30], [30, 60, 200]],
        "opacity": {"min": 0.6, "max": 1.0},
        "min_contrast": 40,
    }
    cfg["degradation"] = {
        "enabled": True,
        "blur_sigma": 0.7,
        "noise_std": 5.0,
        "jpeg_quality": 75,
        "fade_factor": 0.85,
    }

    sdir = generate_split_v2(cfg, "training", root_dir=tmp_path, limit=12)
    report = validate_split_v2(sdir, cfg=cfg)
    assert report["passed"] is True, report

    # Confirm RGB mode preserved through full degradation pipeline
    with Image.open(sdir / "images" / "d05_trn_000000.png") as img:
        assert img.mode == "RGB"

    out_sheet = save_v2_contact_sheet(sdir, tmp_path / "d05_sheet.png", max_samples=12)
    assert out_sheet.exists()

    # Check direct RGB degradation helper too
    white_rgb = Image.fromarray(np.full((32, 32, 3), 255, dtype=np.uint8), mode="RGB")
    deg_rgb = apply_degradation_v2(white_rgb, cfg["degradation"], seed=42)
    assert deg_rgb.mode == "RGB"


def test_v1_backward_compat_loader_multihead_model_and_line_metrics(tmp_path: Path):
    # Create a legacy v1 annotation file and confirm load_annotation_unified normalizes it
    v1_ann = {
        "sample_id": "s01_trn_000000",
        "stage": 1,
        "image": "images/s01_trn_000000.png",
        "image_width": 128,
        "image_height": 128,
        "image_channels": 1,
        "geometry": {"type": "point", "points": [{"id": 0, "x": 64.0, "y": 64.0}], "edges": [], "curves": []},
        "rendering": {"resolution": [128, 128], "background": 255, "supersampling": 4},
        "seed": 100000,
    }
    v1_path = tmp_path / "v1.json"
    v1_path.write_text(json.dumps(v1_ann), encoding="utf-8")
    norm = load_annotation_unified(v1_path)
    assert norm["schema_version"] == "1.0"
    assert norm["geometry"]["points"][0]["id"] == "p000"
    assert norm["targets"]["active_heads"] == ["point"]

    # Load v2 D08 with GeoV2Dataset and pass through MultiHeadGeoDetector
    cfg = load_config("configs/v2/D08.yaml")
    sdir = generate_split_v2(cfg, "training", root_dir=tmp_path, limit=4)
    ds = GeoV2Dataset(sdir, in_channels=3)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_geov2_batch)
    batch = next(iter(loader))

    assert batch["image"].shape == (2, 3, 128, 128)
    assert batch["point_heatmap"].shape == (2, 1, 128, 128)
    assert batch["line_mask"].shape == (2, 1, 128, 128)
    assert batch["endpoint_heatmap"].shape == (2, 1, 128, 128)

    model = MultiHeadGeoDetector(in_channels=3, base_channels=8)
    out = model(batch["image"])
    assert out["point_heatmap"].shape == (2, 1, 128, 128)
    assert out["line_mask"].shape == (2, 1, 128, 128)
    assert out["endpoint_heatmap"].shape == (2, 1, 128, 128)

    # Line metrics sanity check
    gt_m = batch["line_mask"].squeeze(1).numpy()
    assert compute_mask_iou(gt_m[0], gt_m[0]) == 1.0
    assert compute_dice(gt_m[0], gt_m[0]) == 1.0
    recs = evaluate_line_mask_batch(gt_m, gt_m, batch["sample_id"])
    summary = summarize_line_metrics(recs)
    assert summary["pass_rate"] == 1.0
