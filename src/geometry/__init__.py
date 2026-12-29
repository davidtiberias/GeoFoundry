"""GeoCore: Pure Python + NumPy deterministic Geometry Truth Engine (zero PyTorch dependency)."""

from src.geometry.point import (
    Point2D,
    euclidean_distance,
    generate_gaussian_heatmap,
    points_within_bounds,
)

__all__ = [
    "Point2D",
    "euclidean_distance",
    "generate_gaussian_heatmap",
    "points_within_bounds",
]
