"""Pure Python + NumPy 2D line segment primitives, relationship predicates, and masks.

Part of GeoCore (zero PyTorch dependency).
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from src.geometry.point import Point2D


@dataclass(frozen=True)
class LineSegment2D:
    """Immutable 2D line segment in image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    id: str = "l000"

    @property
    def start(self) -> Point2D:
        return Point2D(x=self.x1, y=self.y1, id=0)

    @property
    def end(self) -> Point2D:
        return Point2D(x=self.x2, y=self.y2, id=1)

    @property
    def length(self) -> float:
        return float(math.hypot(self.x2 - self.x1, self.y2 - self.y1))

    @property
    def angle_deg(self) -> float:
        """Undirected orientation angle normalized to [0, 180)."""
        ang = math.degrees(math.atan2(self.y2 - self.y1, self.x2 - self.x1)) % 180.0
        # Guard against floating-point rounding yielding exactly 180.0
        return 0.0 if abs(ang - 180.0) < 1e-9 else float(ang)

    def to_dict(self) -> dict:
        ang = round(self.angle_deg, 4)
        if ang >= 180.0:
            ang = 0.0
        return {
            "id": str(self.id),
            "x1": round(float(self.x1), 4),
            "y1": round(float(self.y1), 4),
            "x2": round(float(self.x2), 4),
            "y2": round(float(self.y2), 4),
            "length": round(self.length, 4),
            "angle_deg": ang,
        }


def line_within_bounds(
    line: LineSegment2D,
    width: int,
    height: int,
    margin: float = 0.0,
) -> bool:
    """Return True if both endpoints lie within [margin, width - margin] x [margin, height - margin]."""
    return (
        margin <= line.x1 <= width - margin
        and margin <= line.y1 <= height - margin
        and margin <= line.x2 <= width - margin
        and margin <= line.y2 <= height - margin
    )


def point_to_segment_projection(pt: Point2D, seg: LineSegment2D) -> Tuple[float, float, float, float]:
    """Return (distance_px, t, proj_x, proj_y) for point pt projected onto segment seg.

    t is clamped to [0, 1]: t==0 is start, t==1 is end.
    """
    dx = seg.x2 - seg.x1
    dy = seg.y2 - seg.y1
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-12:
        dist = math.hypot(pt.x - seg.x1, pt.y - seg.y1)
        return float(dist), 0.0, float(seg.x1), float(seg.y1)

    t = ((pt.x - seg.x1) * dx + (pt.y - seg.y1) * dy) / len_sq
    t = max(0.0, min(1.0, t))
    proj_x = seg.x1 + t * dx
    proj_y = seg.y1 + t * dy
    dist = math.hypot(pt.x - proj_x, pt.y - proj_y)
    return float(dist), float(t), float(proj_x), float(proj_y)


def point_to_segment_distance(pt: Point2D, seg: LineSegment2D) -> float:
    """Return Euclidean distance in pixels from point pt to line segment seg."""
    return point_to_segment_projection(pt, seg)[0]


def segment_intersection(
    a: LineSegment2D,
    b: LineSegment2D,
    tol: float = 1e-9,
) -> Optional[Tuple[float, float, float, float]]:
    """Return (ix, iy, t_a, t_b) if non-parallel segments a and b intersect, else None."""
    dax, day = a.x2 - a.x1, a.y2 - a.y1
    dbx, dby = b.x2 - b.x1, b.y2 - b.y1
    denom = dax * dby - day * dbx
    if abs(denom) < tol:
        return None

    rx, ry = b.x1 - a.x1, b.y1 - a.y1
    t = (rx * dby - ry * dbx) / denom
    u = (rx * day - ry * dax) / denom
    if -tol <= t <= 1.0 + tol and -tol <= u <= 1.0 + tol:
        t_c = max(0.0, min(1.0, t))
        u_c = max(0.0, min(1.0, u))
        ix = a.x1 + t_c * dax
        iy = a.y1 + t_c * day
        return float(ix), float(iy), float(t_c), float(u_c)
    return None


def segments_are_collinear(a: LineSegment2D, b: LineSegment2D, angle_tol_deg: float = 2.0) -> bool:
    """Return True if two segments share direction (mod 180) within angle_tol_deg."""
    diff = abs(a.angle_deg - b.angle_deg)
    diff = min(diff, 180.0 - diff)
    return diff <= angle_tol_deg


def segment_to_segment_distance(a: LineSegment2D, b: LineSegment2D) -> float:
    """Return minimum Euclidean distance between two closed line segments."""
    if segment_intersection(a, b) is not None:
        return 0.0
    return float(
        min(
            point_to_segment_distance(a.start, b),
            point_to_segment_distance(a.end, b),
            point_to_segment_distance(b.start, a),
            point_to_segment_distance(b.end, a),
        )
    )


def classify_point_line_relationship(
    pt: Point2D,
    seg: LineSegment2D,
    pt_radius: float = 0.0,
    line_thickness: float = 0.0,
    contact_tol: float = 0.5,
    near_gap_range: Tuple[float, float] = (2.0, 6.0),
) -> Dict[str, Any]:
    """Classify the exact geometric relationship (R0-R4) between a point and a line."""
    dist_start = math.hypot(pt.x - seg.x1, pt.y - seg.y1)
    dist_end = math.hypot(pt.x - seg.x2, pt.y - seg.y2)
    dist_seg, _t, proj_x, proj_y = point_to_segment_projection(pt, seg)
    surface_gap = dist_seg - (pt_radius + line_thickness * 0.5)

    if dist_start <= contact_tol and dist_start <= dist_end:
        return {
            "type": "endpoint_contact",
            "distance_px": round(dist_start, 4),
            "contact_point": [round(seg.x1, 4), round(seg.y1, 4)],
            "meta": {"endpoint": "start"},
            "role": "endpoint",
        }
    if dist_end <= contact_tol:
        return {
            "type": "endpoint_contact",
            "distance_px": round(dist_end, 4),
            "contact_point": [round(seg.x2, 4), round(seg.y2, 4)],
            "meta": {"endpoint": "end"},
            "role": "endpoint",
        }
    if dist_seg <= contact_tol:
        return {
            "type": "overlap",
            "distance_px": round(dist_seg, 4),
            "contact_point": [round(proj_x, 4), round(proj_y, 4)],
            "meta": {"subtype": "point_on_line_interior"},
            "role": "interior_overlap",
        }

    near_max = near_gap_range[1]
    if surface_gap <= 0.0:
        return {
            "type": "overlap",
            "distance_px": round(dist_seg, 4),
            "contact_point": [round(proj_x, 4), round(proj_y, 4)],
            "meta": {"subtype": "disk_overlaps_stroke", "surface_gap_px": round(surface_gap, 4)},
            "role": "interior_overlap",
        }
    if surface_gap <= near_max:
        return {
            "type": "near_contact",
            "distance_px": round(dist_seg, 4),
            "contact_point": [round(proj_x, 4), round(proj_y, 4)],
            "meta": {"surface_gap_px": round(surface_gap, 4)},
            "role": "near_miss",
        }
    return {
        "type": "independent",
        "distance_px": round(dist_seg, 4),
        "contact_point": None,
        "meta": {"surface_gap_px": round(surface_gap, 4)},
        "role": "standalone",
    }


def classify_line_line_relationship(
    a: LineSegment2D,
    b: LineSegment2D,
    thick_a: float = 0.0,
    thick_b: float = 0.0,
    contact_tol: float = 0.5,
    near_gap_range: Tuple[float, float] = (2.0, 6.0),
) -> Dict[str, Any]:
    """Classify the exact geometric relationship (R0-R4) between two line segments."""
    inter = segment_intersection(a, b)
    if inter is not None:
        ix, iy, _ta, _tb = inter
        a_end_d = min(math.hypot(ix - a.x1, iy - a.y1), math.hypot(ix - a.x2, iy - a.y2))
        b_end_d = min(math.hypot(ix - b.x1, iy - b.y1), math.hypot(ix - b.x2, iy - b.y2))
        if a_end_d <= contact_tol or b_end_d <= contact_tol:
            return {
                "type": "endpoint_contact",
                "distance_px": 0.0,
                "contact_point": [round(ix, 4), round(iy, 4)],
                "meta": {"subtype": "line_junction"},
            }
        return {
            "type": "intersection",
            "distance_px": 0.0,
            "contact_point": [round(ix, 4), round(iy, 4)],
            "meta": {},
        }

    dist = segment_to_segment_distance(a, b)
    surface_gap = dist - 0.5 * (thick_a + thick_b)
    if surface_gap <= 0.0:
        return {
            "type": "overlap",
            "distance_px": round(dist, 4),
            "contact_point": None,
            "meta": {
                "subtype": "collinear_or_stroke_overlap",
                "collinear": segments_are_collinear(a, b),
                "surface_gap_px": round(surface_gap, 4),
            },
        }
    if surface_gap <= near_gap_range[1]:
        return {
            "type": "near_contact",
            "distance_px": round(dist, 4),
            "contact_point": None,
            "meta": {"surface_gap_px": round(surface_gap, 4)},
        }
    return {
        "type": "independent",
        "distance_px": round(dist, 4),
        "contact_point": None,
        "meta": {"surface_gap_px": round(surface_gap, 4)},
    }


def classify_point_point_relationship(
    a: Point2D,
    b: Point2D,
    rad_a: float = 0.0,
    rad_b: float = 0.0,
    near_gap_range: Tuple[float, float] = (2.0, 6.0),
) -> Dict[str, Any]:
    """Classify relationship (R0, R3, R4) between two point disks."""
    dist = math.hypot(a.x - b.x, a.y - b.y)
    surface_gap = dist - (rad_a + rad_b)
    if surface_gap <= 0.0:
        return {
            "type": "overlap",
            "distance_px": round(dist, 4),
            "contact_point": [round(0.5 * (a.x + b.x), 4), round(0.5 * (a.y + b.y), 4)],
            "meta": {"surface_gap_px": round(surface_gap, 4)},
        }
    if surface_gap <= near_gap_range[1]:
        return {
            "type": "near_contact",
            "distance_px": round(dist, 4),
            "contact_point": None,
            "meta": {"surface_gap_px": round(surface_gap, 4)},
        }
    return {
        "type": "independent",
        "distance_px": round(dist, 4),
        "contact_point": None,
        "meta": {"surface_gap_px": round(surface_gap, 4)},
    }


def generate_line_mask_heatmap(
    lines: Iterable[LineSegment2D],
    width: int,
    height: int,
    sigma: float = 1.5,
) -> np.ndarray:
    """Generate a continuous float32 [0, 1] Gaussian distance-field mask for line segments."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    mask = np.zeros((height, width), dtype=np.float32)
    xs = np.arange(width, dtype=np.float32)[None, :]
    ys = np.arange(height, dtype=np.float32)[:, None]
    denom = 2.0 * (sigma ** 2)

    for seg in lines:
        dx = np.float32(seg.x2 - seg.x1)
        dy = np.float32(seg.y2 - seg.y1)
        len_sq = dx * dx + dy * dy
        if len_sq < 1e-12:
            dist_sq = (xs - np.float32(seg.x1)) ** 2 + (ys - np.float32(seg.y1)) ** 2
        else:
            t = ((xs - np.float32(seg.x1)) * dx + (ys - np.float32(seg.y1)) * dy) / len_sq
            t = np.clip(t, 0.0, 1.0)
            px = np.float32(seg.x1) + t * dx
            py = np.float32(seg.y1) + t * dy
            dist_sq = (xs - px) ** 2 + (ys - py) ** 2
        mask = np.maximum(mask, np.exp(-dist_sq / denom).astype(np.float32))

    return mask


def generate_endpoint_heatmap(
    lines: Iterable[LineSegment2D],
    width: int,
    height: int,
    sigma: float = 2.0,
) -> np.ndarray:
    """Generate a float32 [0, 1] Gaussian peak heatmap at every line segment endpoint."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    hm = np.zeros((height, width), dtype=np.float32)
    xs = np.arange(width, dtype=np.float32)[None, :]
    ys = np.arange(height, dtype=np.float32)[:, None]
    denom = 2.0 * (sigma ** 2)

    for seg in lines:
        for ex, ey in ((seg.x1, seg.y1), (seg.x2, seg.y2)):
            dist_sq = (xs - np.float32(ex)) ** 2 + (ys - np.float32(ey)) ** 2
            hm = np.maximum(hm, np.exp(-dist_sq / denom).astype(np.float32))

    return hm
