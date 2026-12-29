"""Pure Python + NumPy point primitives and heatmap truth generation."""

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np


@dataclass(frozen=True)
class Point2D:
    """Immutable 2D geometric point in pixel coordinates."""

    x: float
    y: float
    id: int = 0

    def as_array(self) -> np.ndarray:
        """Return coordinates as a float64 NumPy array [x, y]."""
        return np.array([self.x, self.y], dtype=np.float64)

    def to_dict(self) -> dict:
        """Serialize to annotation dictionary."""
        return {"id": int(self.id), "x": float(self.x), "y": float(self.y)}


def euclidean_distance(a: Point2D, b: Point2D) -> float:
    """Compute Euclidean distance in pixels between two Point2D instances."""
    return float(np.linalg.norm(a.as_array() - b.as_array()))


def points_within_bounds(
    points: Iterable[Point2D],
    width: int,
    height: int,
    margin: float = 0.0,
) -> bool:
    """Return True if all points lie within [margin, width - margin] x [margin, height - margin]."""
    for pt in points:
        if pt.x < margin or pt.x > (width - margin):
            return False
        if pt.y < margin or pt.y > (height - margin):
            return False
    return True


def generate_gaussian_heatmap(
    points: Iterable[Point2D],
    width: int,
    height: int,
    sigma: float = 2.5,
) -> np.ndarray:
    """Generate a single-channel float32 ground-truth Gaussian peak heatmap in [0, 1].

    Multiple points are combined via element-wise maximum so peaks remain normalized to 1.0.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    heatmap = np.zeros((height, width), dtype=np.float32)
    xs = np.arange(width, dtype=np.float32)[None, :]
    ys = np.arange(height, dtype=np.float32)[:, None]
    denom = 2.0 * (sigma ** 2)

    for pt in points:
        dist_sq = (xs - np.float32(pt.x)) ** 2 + (ys - np.float32(pt.y)) ** 2
        gaussian = np.exp(-dist_sq / denom).astype(np.float32)
        heatmap = np.maximum(heatmap, gaussian)

    return heatmap


def extract_peak_coordinate(heatmap: np.ndarray) -> Tuple[float, float, float]:
    """Extract the highest-confidence (x, y, confidence) from a 2D heatmap."""
    if heatmap.ndim != 2:
        raise ValueError(f"Expected 2D heatmap, got shape {heatmap.shape}")
    flat_idx = int(np.argmax(heatmap))
    y_idx, x_idx = np.unravel_index(flat_idx, heatmap.shape)
    confidence = float(heatmap[y_idx, x_idx])
    return float(x_idx), float(y_idx), confidence
