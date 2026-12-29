"""Tests for deterministic reproducibility across dataset generation and model forward pass."""

import numpy as np
import torch

from src.data.geometry_factory import generate_single_point_spec
from src.data.renderer import render_geometry
from src.models.point_detector import PointDetector
from src.utils.config import load_config
from src.utils.seed import set_global_seed


def test_dataset_generation_is_deterministic():
    ds_cfg = {
        "name": "single_point_test",
        "stage": 1,
        "resolution": {"width": 128, "height": 128},
        "geometry": {
            "type": "point",
            "count": 1,
            "position": {"random": True, "margin": 8, "subpixel": True},
            "radius": {"min": 1.0, "max": 4.0},
        },
        "rendering": {
            "background": 255,
            "foreground": {"min": 0, "max": 40},
            "antialiasing": True,
            "supersampling": 4,
        },
    }

    spec_a = generate_single_point_spec("s01_000001", ds_cfg, sample_seed=999)
    spec_b = generate_single_point_spec("s01_000001", ds_cfg, sample_seed=999)
    assert spec_a == spec_b

    img_a = np.asarray(render_geometry(spec_a, ds_cfg["rendering"]))
    img_b = np.asarray(render_geometry(spec_b, ds_cfg["rendering"]))
    assert np.array_equal(img_a, img_b)


def test_model_initialization_is_deterministic():
    set_global_seed(42, deterministic=True)
    m1 = PointDetector(in_channels=1, base_channels=8)
    x = torch.ones(1, 1, 128, 128)
    y1 = m1(x).detach().numpy()

    set_global_seed(42, deterministic=True)
    m2 = PointDetector(in_channels=1, base_channels=8)
    y2 = m2(x).detach().numpy()

    assert np.allclose(y1, y2)
