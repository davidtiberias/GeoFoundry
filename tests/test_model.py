"""Tests for GeoMind PointDetector, HeatmapMSELoss, and GeometryPredictor."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.inference.predictor import GeometryPredictor
from src.models.point_detector import PointDetector
from src.training.checkpoint import save_checkpoint
from src.training.losses import HeatmapMSELoss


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
    res = predictor.predict(img)
    assert res["stage"] == 1
    assert res["heatmap"].shape == (128, 128)
    assert len(res["points"]) == 1
