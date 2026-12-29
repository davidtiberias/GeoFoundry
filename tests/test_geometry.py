"""Tests for GeoCore (pure Python + NumPy, zero PyTorch dependency)."""

import sys

import numpy as np
import pytest

from src.geometry.point import (
    Point2D,
    euclidean_distance,
    extract_peak_coordinate,
    generate_gaussian_heatmap,
    points_within_bounds,
)


def test_point_distance_and_bounds():
    a = Point2D(x=0.0, y=0.0, id=0)
    b = Point2D(x=3.0, y=4.0, id=1)
    assert euclidean_distance(a, b) == pytest.approx(5.0)
    assert points_within_bounds([a, b], width=128, height=128, margin=0.0)
    assert not points_within_bounds([a, b], width=128, height=128, margin=1.0)


def test_gaussian_heatmap_peak_matches_point():
    pt = Point2D(x=42.0, y=77.0, id=0)
    hm = generate_gaussian_heatmap([pt], width=128, height=128, sigma=2.5)
    assert hm.shape == (128, 128)
    assert hm.dtype == np.float32
    px, py, conf = extract_peak_coordinate(hm)
    assert px == 42.0
    assert py == 77.0
    assert conf == pytest.approx(1.0, abs=1e-5)


def test_geocore_does_not_require_torch():
    # Verify src.geometry.point module itself does not import torch
    import src.geometry.point as point_mod
    assert "torch" not in point_mod.__dict__
    assert isinstance(sys.modules["src.geometry.point"], object)
