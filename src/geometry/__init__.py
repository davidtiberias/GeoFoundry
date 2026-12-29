"""GeoCore: Pure Python + NumPy deterministic Geometry Truth Engine (zero PyTorch dependency)."""

from src.geometry.point import (
    Point2D,
    euclidean_distance,
    extract_multi_peaks,
    extract_peak_coordinate,
    generate_gaussian_heatmap,
    match_points_one_to_one,
    points_within_bounds,
)

__all__ = [
    "Point2D",
    "euclidean_distance",
    "extract_multi_peaks",
    "extract_peak_coordinate",
    "generate_gaussian_heatmap",
    "match_points_one_to_one",
    "points_within_bounds",
]
