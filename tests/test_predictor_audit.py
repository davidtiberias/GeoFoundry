"""Audit tests verifying GeometryPredictor, line/endpoint metrics, config normalization, and evaluate.py."""

import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from scripts.generate_dataset_v2 import generate_split_v2
from src.evaluation.line_metrics import evaluate_line_mask_batch, summarize_line_metrics
from src.evaluation.metrics import evaluate_multi_point_batch, summarize_multi_point_metrics
from src.evaluation.visualize import save_prediction_diagnostic
from src.geometry.line import LineSegment2D, generate_endpoint_heatmap, generate_line_mask_heatmap
from src.inference.predictor import GeometryPredictor
from src.models.multi_head_detector import MultiHeadGeoDetector
from src.models.point_detector import PointDetector
from src.training.checkpoint import save_checkpoint
from src.training.train import normalize_training_config
from src.utils.config import load_config


def test_normalize_training_config_geometry_types():
    d01 = normalize_training_config(load_config("configs/v2/D01.yaml"))
    d02 = normalize_training_config(load_config("configs/v2/D02.yaml"))
    d03 = normalize_training_config(load_config("configs/v2/D03.yaml"))
    d04 = normalize_training_config(load_config("configs/v2/D04.yaml"))
    d05 = normalize_training_config(load_config("configs/v2/D05.yaml"))
    d09 = normalize_training_config(load_config("configs/v2/D09.yaml"))
    d10 = normalize_training_config(load_config("configs/v2/D10.yaml"))

    assert d01["dataset"]["geometry"]["type"] == "point"
    assert d02["dataset"]["geometry"]["type"] == "point_collection"
    assert d03["dataset"]["geometry"]["type"] == "line"
    assert d04["dataset"]["geometry"]["type"] == "line_collection"
    assert d05["dataset"]["geometry"]["type"] == "mixed_primitives"
    assert d09["dataset"]["geometry"]["type"] == "point_collection"
    assert d10["dataset"]["geometry"]["type"] == "line_collection"


def test_geometry_predictor_autodetects_channels_and_endpoints(tmp_path: Path):
    # Save a non-default MultiHeadGeoDetector (in_channels=3, base_channels=6)
    mh = MultiHeadGeoDetector(in_channels=3, base_channels=6)
    opt = torch.optim.Adam(mh.parameters(), lr=1e-3)
    ckpt = tmp_path / "mh_c3_b6.pt"
    save_checkpoint(mh, opt, epoch=3, metrics={}, path=ckpt)

    # Load WITHOUT specifying in_channels/base_channels or multi_point
    predictor = GeometryPredictor(checkpoint_path=ckpt, device="auto", confidence_threshold=0.0)
    assert predictor.is_multi_head is True
    assert predictor.in_channels == 3
    assert predictor.base_channels == 6
    assert predictor.multi_point is True

    rgb = Image.fromarray(np.full((64, 64, 3), 255, dtype=np.uint8), mode="RGB")  # also tests resize
    res = predictor.predict(rgb)
    assert res["architecture"] == "multi_head"
    assert res["heatmap"].shape == (128, 128)
    assert res["line_mask"].shape == (128, 128)
    assert res["endpoint_heatmap"].shape == (128, 128)
    assert "endpoints" in res and isinstance(res["endpoints"], list)
    assert "line_active_pixels" in res

    # Also verify PointDetector 1-channel auto-detection
    pt = PointDetector(in_channels=1, base_channels=5)
    pt_ckpt = tmp_path / "pt_c1_b5.pt"
    save_checkpoint(pt, torch.optim.Adam(pt.parameters(), lr=1e-3), epoch=1, metrics={}, path=pt_ckpt)
    p2 = GeometryPredictor(checkpoint_path=pt_ckpt, device="cpu", confidence_threshold=0.0)
    assert p2.is_multi_head is False
    assert p2.in_channels == 1
    assert p2.base_channels == 5
    r2 = p2.predict(rgb)
    assert r2["architecture"] == "point_only"
    assert "line_mask" not in r2


def test_line_and_endpoint_metrics_and_zero_point_summary():
    seg = LineSegment2D(20.0, 40.0, 100.0, 80.0, id="l000")
    lm = generate_line_mask_heatmap([seg], 128, 128, sigma=1.5)
    ep = generate_endpoint_heatmap([seg], 128, 128, sigma=2.0)

    recs = evaluate_line_mask_batch(
        pred_masks=lm[None, :, :],
        target_masks=lm[None, :, :],
        sample_ids=["d03_tst_000000"],
        pred_endpoints=[ep],
        gt_lines_list=[np.array([[20.0, 40.0, 100.0, 80.0]], dtype=np.float32)],
    )
    summary = summarize_line_metrics(recs)
    assert summary["mean_iou"] == pytest.approx(1.0)
    assert summary["mean_dice"] == pytest.approx(1.0)
    assert summary["mean_ep_precision"] == pytest.approx(1.0)
    assert summary["mean_ep_recall"] == pytest.approx(1.0)
    assert summary["mean_ep_err_px"] == pytest.approx(0.0)

    # Zero-GT-point summary should return 0.0 error instead of 999.0
    zero_recs = evaluate_multi_point_batch(
        pred_heatmaps=np.zeros((1, 128, 128), dtype=np.float32),
        gt_points_list=[np.zeros((0, 2), dtype=np.float32)],
        sample_ids=["d03_tst_000000"],
    )
    z_sum = summarize_multi_point_metrics(zero_recs)
    assert z_sum["mean_localization_error_px"] == 0.0
    assert z_sum["pass_rate"] == 1.0


def test_evaluate_cli_supports_multihead_and_saves_diagnostics(tmp_path: Path):
    cfg = copy.deepcopy(load_config("configs/v2/D05.yaml"))
    ds_root = tmp_path / "ds"
    generate_split_v2(cfg, "testing", root_dir=ds_root, limit=3)

    exp_dir = tmp_path / "exp_d05"
    ckpt_path = exp_dir / "checkpoints" / "best_model.pt"
    mh = MultiHeadGeoDetector(in_channels=3, base_channels=4)
    save_checkpoint(mh, torch.optim.Adam(mh.parameters(), lr=1e-3), epoch=1, metrics={}, path=ckpt_path)

    cfg_path = tmp_path / "d05_eval.yaml"
    import yaml
    cfg["collection"]["root_dir"] = str(ds_root)
    cfg["training"] = {"device": "cpu", "batch_size": 2}
    cfg["evaluation"] = {"confidence_threshold": 0.35, "tolerance_px": 2.0, "min_peak_distance": 5, "max_visual_diagnostics": 2, "max_failure_cases": 2}
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "scripts/evaluate.py", "--config", str(cfg_path), "--experiment", str(exp_dir), "--split", "testing"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    eval_json = json.loads((exp_dir / "eval_testing.json").read_text(encoding="utf-8"))
    assert eval_json["summary"]["architecture"] == "multi_head"
    assert "points" in eval_json["summary"]
    assert "lines" in eval_json["summary"]
    assert len(list((exp_dir / "predictions" / "testing").glob("*.png"))) >= 1

    # Also test RGB + multi-point + line diagnostic rendering directly
    rgb = np.full((128, 128, 3), 255, dtype=np.uint8)
    out_png = save_prediction_diagnostic(
        image=rgb,
        heatmap=np.zeros((128, 128), dtype=np.float32),
        record={"status": "PASSED", "ground_truth": [[20, 20], [50, 50]], "prediction": [[20, 20]], "iou": 0.85, "confidence": 0.9},
        output_path=tmp_path / "diag.png",
        line_mask=np.zeros((128, 128), dtype=np.float32),
        gt_lines=np.array([[10, 10, 100, 100]], dtype=np.float32),
        endpoint_heatmap=np.zeros((128, 128), dtype=np.float32),
    )
    assert out_png.exists()
