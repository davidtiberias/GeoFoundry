"""Pure Python + NumPy point primitives and heatmap truth generation."""

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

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


def extract_multi_peaks(
    heatmap: np.ndarray,
    threshold: float = 0.3,
    min_distance: int = 5,
    max_peaks: int = 50,
) -> List[Tuple[float, float, float]]:
    """Extract multiple local-maximum (x, y, confidence) peaks via greedy NMS."""
    if heatmap.ndim != 2:
        raise ValueError(f"Expected 2D heatmap, got shape {heatmap.shape}")

    h, w = heatmap.shape
    ys, xs = np.where(heatmap >= threshold)
    if len(xs) == 0:
        return []

    scores = heatmap[ys, xs]
    order = np.argsort(-scores)
    selected: List[Tuple[float, float, float]] = []
    min_dist_sq = float(min_distance ** 2)

    for idx in order:
        x = float(xs[idx])
        y = float(ys[idx])
        conf = float(scores[idx])

        # Local 3x3 maximum check
        x0, x1 = max(0, int(x) - 1), min(w, int(x) + 2)
        y0, y1 = max(0, int(y) - 1), min(h, int(y) + 2)
        if conf < float(np.max(heatmap[y0:y1, x0:x1])):
            continue

        if any((x - sx) ** 2 + (y - sy) ** 2 < min_dist_sq for sx, sy, _ in selected):
            continue

        selected.append((x, y, conf))
        if len(selected) >= max_peaks:
            break

    return selected


def match_points_one_to_one(
    gt_points: Sequence[Point2D],
    pred_points: Sequence[Point2D],
    tolerance_px: float = 2.0,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """Greedy one-to-one matching between GT and predicted points within tolerance_px.

    Returns (matches, unmatched_gt_indices, unmatched_pred_indices) where each match
    is (gt_idx, pred_idx, distance_px).
    """
    candidates: List[Tuple[float, int, int]] = []
    for gi, gp in enumerate(gt_points):
        for pi, pp in enumerate(pred_points):
            dist = euclidean_distance(gp, pp)
            if dist <= tolerance_px:
                candidates.append((dist, gi, pi))

    candidates.sort(key=lambda item: item[0])
    used_gt = set()
    used_pred = set()
    matches: List[Tuple[int, int, float]] = []

    for dist, gi, pi in candidates:
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        matches.append((gi, pi, dist))

    unmatched_gt = [i for i in range(len(gt_points)) if i not in used_gt]
    unmatched_pred = [i for i in range(len(pred_points)) if i not in used_pred]
    return matches, unmatched_gt, unmatched_pred
