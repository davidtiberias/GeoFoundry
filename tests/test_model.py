"""Tests for GeoMind PointDetector, HeatmapMSELoss, and GeometryPredictor."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.inference.predictor import GeometryPredictor
from src.models.point_detector import PointDetector
from src.training.checkpoint import save_checkpoint
from src.training.losses import HeatmapMSELoss
from src.training.registry import promote_model


def test_point_detector_forward_and_loss():
    model = PointDetector(in_channels=1, base_channels=8)
    x = torch.rand(2, 1, 128, 128)
    out = model(x)
    assert out.shape == (2, 1, 128, 128)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0

    criterion = HeatmapMSELoss()
    loss = criterion(out, torch.zeros_like(out))
    assert float(loss.item()) >= 0.0


def test_geometry_predictor_roundtrip(tmp_path: Path):
    model = PointDetector(in_channels=1, base_channels=8)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ckpt_path = tmp_path / "model.pt"
    save_checkpoint(model, opt, epoch=1, metrics={"val_loss": 0.1}, path=ckpt_path)

    predictor = GeometryPredictor(checkpoint_path=ckpt_path, base_channels=8, confidence_threshold=0.0)
    img = Image.fromarray(np.full((128, 128), 255, dtype=np.uint8), mode="L")
    rgb_res = predictor.predict(img)
    assert rgb_res["stage"] == 1


def test_promote_model_writes_approved_and_registry(tmp_path: Path):
    ckpt = tmp_path / "best_model.pt"
    ckpt.write_bytes(b"dummy-weights")
    approved_dir = tmp_path / "models" / "approved"

    entry = promote_model(
        checkpoint_path=ckpt,
        approved_dir=approved_dir,
        model_name="geo_point_detector_v001",
        stage="stage_01/single_point",
        experiment_id="experiment_001",
    )
    assert (approved_dir / "geo_point_detector_v001.pt").exists()
    assert (approved_dir / "registry.json").exists()
    assert entry["file"] == "geo_point_detector_v001.pt"
