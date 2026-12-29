"""Tests for Stage 01B (Multiple Dot Detection with RGB support)."""

import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from scripts.generate_dataset import generate_split
from src.data.dataset import GeoPointDataset, collate_geopoint_batch
from src.data.validator import validate_split_directory
from src.evaluation.metrics import evaluate_multi_point_batch, summarize_multi_point_metrics
from src.geometry.point import (
    Point2D,
    extract_multi_peaks,
    generate_gaussian_heatmap,
    match_points_one_to_one,
)
from src.inference.predictor import GeometryPredictor
from src.models.point_detector import PointDetector
from src.training.checkpoint import save_checkpoint
from src.utils.config import load_config


def test_multi_peak_extraction_and_one_to_one_matching():
    pts = [Point2D(20.0, 30.0, 0), Point2D(90.0, 80.0, 1), Point2D(50.0, 100.0, 2)]
    hm = generate_gaussian_heatmap(pts, width=128, height=128, sigma=2.5)
    peaks = extract_multi_peaks(hm, threshold=0.5, min_distance=5)
    assert len(peaks) == 3

    pred_pts = [Point2D(px, py, i) for i, (px, py, _c) in enumerate(peaks)]
    matches, un_gt, un_pr = match_points_one_to_one(pts, pred_pts, tolerance_px=1.0)
    assert len(matches) == 3
    assert un_gt == []
    assert un_pr == []


def test_stage_01b_dataset_generation_and_loading(tmp_path: Path):
    ds_cfg = {
        "name": "multiple_dots_test",
        "stage": 1,
        "substage": 1,
        "resolution": {"width": 128, "height": 128, "channels": 3},
        "geometry": {
            "type": "point_collection",
            "count": {"min": 1, "max": 10},
            "position": {"random": True, "margin": 8, "subpixel": True, "minimum_separation": 10},
            "radius": {"min": 1.0, "max": 5.0},
        },
        "rendering": {
            "background": [255, 255, 255],
            "antialiasing": True,
            "supersampling": 4,
            "colors": {"mode": "black", "values": [[0, 0, 0]]},
        },
    }

    split_dir = generate_split(
        split_name="training",
        count=8,
        base_seed=400000,
        dataset_cfg=ds_cfg,
        root_dir=tmp_path,
    )

    report = validate_split_directory(split_dir, expected_count=(1, 10))
    assert report["passed"] is True
    assert report["valid_samples"] == 8

    dataset = GeoPointDataset(split_dir, heatmap_sigma=2.5, in_channels=3)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate_geopoint_batch)
    batch = next(iter(loader))

    assert batch["image"].shape == (4, 3, 128, 128)
    assert batch["target_heatmap"].shape == (4, 1, 128, 128)
    assert len(batch["gt_points"]) == 4

    # Verify minimum separation invariant on generated sample
    gt_arr = batch["gt_points"][0].numpy()
    for i in range(len(gt_arr)):
        for j in range(i + 1, len(gt_arr)):
            dist = math.hypot(gt_arr[i][0] - gt_arr[j][0], gt_arr[i][1] - gt_arr[j][1])
            assert dist >= 10.0 - 1e-4


def test_multi_point_metrics_and_predictor(tmp_path: Path):
    pts = [Point2D(25.0, 25.0, 0), Point2D(75.0, 75.0, 1)]
    hm = generate_gaussian_heatmap(pts, width=128, height=128, sigma=2.5)
    records = evaluate_multi_point_batch(
        pred_heatmaps=hm[None, :, :],
        gt_points_list=[np.array([[25.0, 25.0], [75.0, 75.0]])],
        sample_ids=["s01b_000000"],
        confidence_threshold=0.35,
        tolerance_px=2.0,
    )
    summary = summarize_multi_point_metrics(records)
    assert summary["count_accuracy"] == 1.0
    assert summary["precision"] == 1.0
    assert summary["recall"] == 1.0

    model = PointDetector(in_channels=3, base_channels=8)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ckpt_path = tmp_path / "mp.pt"
    save_checkpoint(model, opt, epoch=1, metrics={}, path=ckpt_path)

    predictor = GeometryPredictor(
        checkpoint_path=ckpt_path,
        in_channels=3,
        base_channels=8,
        multi_point=True,
        confidence_threshold=0.35,
    )
    rgb_img = Image.fromarray(np.full((128, 128, 3), 255, dtype=np.uint8), mode="RGB")
    res = predictor.predict(rgb_img)
    assert res["heatmap"].shape == (128, 128)
