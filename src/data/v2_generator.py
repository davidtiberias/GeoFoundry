"""GeoGenerator v2: Unified configurable factory for D01-D08 and relationships R0-R4."""

from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

from src.geometry.line import (
    LineSegment2D,
    classify_line_line_relationship,
    classify_point_line_relationship,
    classify_point_point_relationship,
    line_within_bounds,
    point_to_segment_distance,
    segment_intersection,
    segment_to_segment_distance,
)
from src.geometry.point import Point2D


RGB = Tuple[int, int, int]


@dataclass(frozen=True)
class PointPrimitiveV2:
    id: str
    x: float
    y: float
    kind: str
    role: str
    radius: float
    color: RGB
    opacity: float
    z_order: int

    def to_point2d(self) -> Point2D:
        return Point2D(x=self.x, y=self.y, id=int(self.id[1:]) if self.id[1:].isdigit() else 0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "x": round(float(self.x), 4),
            "y": round(float(self.y), 4),
            "kind": self.kind,
            "role": self.role,
            "radius": round(float(self.radius), 4),
            "color": [int(c) for c in self.color],
            "opacity": round(float(self.opacity), 4),
            "z_order": int(self.z_order),
        }


@dataclass(frozen=True)
class LinePrimitiveV2:
    id: str
    x1: float
    y1: float
    x2: float
    y2: float
    thickness: float
    cap_style: str
    color: RGB
    opacity: float
    z_order: int

    def to_segment(self) -> LineSegment2D:
        return LineSegment2D(x1=self.x1, y1=self.y1, x2=self.x2, y2=self.y2, id=self.id)

    def to_dict(self) -> Dict[str, Any]:
        seg = self.to_segment()
        d = seg.to_dict()
        d.update(
            {
                "thickness": round(float(self.thickness), 4),
                "cap_style": self.cap_style,
                "color": [int(c) for c in self.color],
                "opacity": round(float(self.opacity), 4),
                "z_order": int(self.z_order),
            }
        )
        return d


@dataclass(frozen=True)
class SampleSpecV2:
    sample_id: str
    collection: str
    config_id: str
    split: str
    milestone: str
    seed: int
    width: int
    height: int
    channels: int
    geometry_type: str
    points: List[PointPrimitiveV2] = field(default_factory=list)
    lines: List[LinePrimitiveV2] = field(default_factory=list)
    relationships: List[Dict[str, Any]] = field(default_factory=list)
    background_type: str = "solid"
    background_color: RGB = (255, 255, 255)
    antialiasing: bool = True
    supersampling: int = 4
    degradation: Dict[str, Any] = field(default_factory=dict)


def color_contrast(rgb: RGB, bg: RGB) -> float:
    """Euclidean RGB distance divided by sqrt(3), scaled to [0, 255]."""
    dr = rgb[0] - bg[0]
    dg = rgb[1] - bg[1]
    db = rgb[2] - bg[2]
    return float(math.sqrt((dr * dr + dg * dg + db * db) / 3.0))


def _sample_rgb_with_contrast(
    rng: random.Random,
    appearance_cfg: Dict[str, Any],
    bg_rgb: RGB,
) -> RGB:
    mode = str(appearance_cfg.get("color_mode", "black")).lower()
    min_contrast = float(appearance_cfg.get("min_contrast", 40.0))

    for _ in range(100):
        if mode == "black":
            rgb = (0, 0, 0)
        elif mode == "grayscale":
            cmin = int(appearance_cfg.get("min", 0))
            cmax = int(appearance_cfg.get("max", 180))
            v = rng.randint(cmin, cmax)
            rgb = (v, v, v)
        elif mode == "palette":
            palette = appearance_cfg.get("values", [[0, 0, 0]])
            chosen = rng.choice(palette)
            rgb = (int(chosen[0]), int(chosen[1]), int(chosen[2]))
        elif mode == "rgb":
            cmin = int(appearance_cfg.get("min", 0))
            cmax = int(appearance_cfg.get("max", 230))
            rgb = (rng.randint(cmin, cmax), rng.randint(cmin, cmax), rng.randint(cmin, cmax))
        else:
            raise ValueError(f"Unsupported color_mode: {mode}")

        if color_contrast(rgb, bg_rgb) >= min_contrast or mode == "black":
            return rgb

    return (0, 0, 0)


def _sample_opacity(rng: random.Random, appearance_cfg: Dict[str, Any]) -> float:
    op = appearance_cfg.get("opacity", {"min": 1.0, "max": 1.0})
    if isinstance(op, dict):
        return float(rng.uniform(float(op.get("min", 1.0)), float(op.get("max", 1.0))))
    return float(op)


def _sample_point_coords(
    rng: random.Random,
    width: int,
    height: int,
    margin: float,
    zone: str,
    subpixel: bool,
) -> Tuple[float, float]:
    zone = zone.lower()
    if zone == "centered":
        x = rng.uniform(width * 0.3, width * 0.7)
        y = rng.uniform(height * 0.3, height * 0.7)
    elif zone == "corners":
        band = max(margin + 1.0, min(width, height) * 0.25)
        cx = rng.choice([0, 1])
        cy = rng.choice([0, 1])
        x = rng.uniform(margin, band) if cx == 0 else rng.uniform(width - band, width - margin)
        y = rng.uniform(margin, band) if cy == 0 else rng.uniform(height - band, height - margin)
    elif zone == "edges":
        band = max(margin + 1.0, min(width, height) * 0.2)
        side = rng.choice(["top", "bottom", "left", "right"])
        if side == "top":
            x, y = rng.uniform(margin, width - margin), rng.uniform(margin, band)
        elif side == "bottom":
            x, y = rng.uniform(margin, width - margin), rng.uniform(height - band, height - margin)
        elif side == "left":
            x, y = rng.uniform(margin, band), rng.uniform(margin, height - margin)
        else:
            x, y = rng.uniform(width - band, width - margin), rng.uniform(margin, height - margin)
    else:
        x = rng.uniform(margin, width - margin)
        y = rng.uniform(margin, height - margin)

    if not subpixel:
        x, y = float(round(x)), float(round(y))
    return float(x), float(y)


def _sample_angle_rad(rng: random.Random, orientation: str) -> float:
    orientation = orientation.lower()
    if orientation == "horizontal":
        return math.radians(rng.uniform(-2.0, 2.0))
    if orientation == "vertical":
        return math.radians(90.0 + rng.uniform(-2.0, 2.0))
    if orientation == "diagonal":
        base = rng.choice([45.0, 135.0])
        return math.radians(base + rng.uniform(-2.0, 2.0))
    return rng.uniform(0.0, math.pi)


def _sample_count(rng: random.Random, count_cfg: Any) -> int:
    if isinstance(count_cfg, dict):
        return rng.randint(int(count_cfg["min"]), int(count_cfg["max"]))
    return int(count_cfg)


def _sample_count_ok(value: int, count_cfg: Any) -> bool:
    if isinstance(count_cfg, dict):
        return int(count_cfg["min"]) <= value <= int(count_cfg["max"])
    return value == int(count_cfg)


def _derive_geometry_type(n_pts: int, n_lines: int) -> str:
    if n_pts > 0 and n_lines == 0:
        return "point" if n_pts == 1 else "point_collection"
    if n_pts == 0 and n_lines > 0:
        return "line" if n_lines == 1 else "line_collection"
    return "mixed_primitives"


def _resolve_relationships(
    points: List[PointPrimitiveV2],
    lines: List[LinePrimitiveV2],
    contact_tol: float,
    near_gap_range: Tuple[float, float],
) -> Tuple[List[Dict[str, Any]], List[PointPrimitiveV2]]:
    """Compute exact geometric relationships (R1-R4) and update point roles."""
    relationships: List[Dict[str, Any]] = []
    roles = {p.id: "standalone" for p in points}
    role_priority = {
        "standalone": 0,
        "near_miss": 1,
        "interior_overlap": 2,
        "intersection": 3,
        "endpoint": 4,
    }

    def _upgrade_role(pid: str, new_role: str) -> None:
        if role_priority.get(new_role, 0) > role_priority.get(roles[pid], 0):
            roles[pid] = new_role

    def _add_rel(source_id: str, target_id: str, info: Dict[str, Any]) -> None:
        rid = f"r{len(relationships):03d}"
        relationships.append(
            {
                "id": rid,
                "type": info["type"],
                "source_id": source_id,
                "target_id": target_id,
                "contact_point": info["contact_point"],
                "distance_px": info["distance_px"],
                "meta": info.get("meta", {}),
            }
        )

    # Point-Line relationships
    for p in points:
        pt2d = p.to_point2d()
        for l in lines:
            info = classify_point_line_relationship(
                pt2d,
                l.to_segment(),
                pt_radius=p.radius,
                line_thickness=l.thickness,
                contact_tol=contact_tol,
                near_gap_range=near_gap_range,
            )
            if info["type"] != "independent":
                _upgrade_role(p.id, info["role"])
                _add_rel(p.id, l.id, info)

    # Line-Line relationships
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            la, lb = lines[i], lines[j]
            info = classify_line_line_relationship(
                la.to_segment(),
                lb.to_segment(),
                thick_a=la.thickness,
                thick_b=lb.thickness,
                contact_tol=contact_tol,
                near_gap_range=near_gap_range,
            )
            if info["type"] != "independent":
                _add_rel(la.id, lb.id, info)

    # Point-Point relationships
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            pa, pb = points[i], points[j]
            info = classify_point_point_relationship(
                pa.to_point2d(),
                pb.to_point2d(),
                rad_a=pa.radius,
                rad_b=pb.radius,
                near_gap_range=near_gap_range,
            )
            if info["type"] != "independent":
                if info["type"] == "near_contact":
                    _upgrade_role(pa.id, "near_miss")
                    _upgrade_role(pb.id, "near_miss")
                elif info["type"] == "overlap":
                    _upgrade_role(pa.id, "interior_overlap")
                    _upgrade_role(pb.id, "interior_overlap")
                _add_rel(pa.id, pb.id, info)

    updated_points = [
        PointPrimitiveV2(
            id=p.id,
            x=p.x,
            y=p.y,
            kind=p.kind,
            role=roles[p.id],
            radius=p.radius,
            color=p.color,
            opacity=p.opacity,
            z_order=p.z_order,
        )
        for p in points
    ]
    return relationships, updated_points


def _is_line_independent(
    seg: LineSegment2D,
    thickness: float,
    existing_lines: List[LinePrimitiveV2],
    existing_points: List[PointPrimitiveV2],
    min_sep: float,
    near_max: float = 6.0,
) -> bool:
    for other in existing_lines:
        dist = segment_to_segment_distance(seg, other.to_segment())
        required = max(min_sep, 0.5 * (thickness + other.thickness) + near_max + 0.5)
        if dist < required:
            return False
    for pt in existing_points:
        dist = point_to_segment_distance(pt.to_point2d(), seg)
        required = max(min_sep, pt.radius + 0.5 * thickness + near_max + 0.5)
        if dist < required:
            return False
    return True


def _is_point_independent(
    pt: Point2D,
    radius: float,
    existing_points: List[PointPrimitiveV2],
    existing_lines: List[LinePrimitiveV2],
    min_sep: float,
    near_max: float = 6.0,
) -> bool:
    for other in existing_points:
        dist = math.hypot(pt.x - other.x, pt.y - other.y)
        required = max(min_sep, radius + other.radius + near_max + 0.5)
        if dist < required:
            return False
    for seg in existing_lines:
        dist = point_to_segment_distance(pt, seg.to_segment())
        required = max(min_sep, radius + 0.5 * seg.thickness + near_max + 0.5)
        if dist < required:
            return False
    return True


def _clip_line_to_rect(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Liang-Barsky exact clipping of segment (x1,y1)-(x2,y2) to axis-aligned box."""
    dx = x2 - x1
    dy = y2 - y1
    p = (-dx, dx, -dy, dy)
    q = (x1 - xmin, xmax - x1, y1 - ymin, ymax - y1)
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if abs(pi) < 1e-12:
            if qi < 0.0:
                return None
        else:
            t = qi / pi
            if pi < 0.0:
                if t > u2:
                    return None
                if t > u1:
                    u1 = t
            else:
                if t < u1:
                    return None
                if t < u2:
                    u2 = t
    return (x1 + u1 * dx, y1 + u1 * dy, x1 + u2 * dx, y1 + u2 * dy)


def _generate_dot_grid_primitives(
    rng: random.Random,
    width: int,
    height: int,
    pts_cfg: Dict[str, Any],
    pattern_cfg: Dict[str, Any],
    pt_app: Dict[str, Any],
    bg_rgb: RGB,
) -> List[PointPrimitiveV2]:
    """Generate a straight (50%) or rotated (50%) regular lattice of dots inside margin."""
    margin = float(pts_cfg.get("margin", 8.0))
    p_kind = str(pts_cfg.get("kind", "explicit"))
    p_subpixel = bool(pts_cfg.get("subpixel", True))
    rad_cfg = pts_cfg.get("radius", {"min": 1.2, "max": 3.5})
    uniform_style = bool(pattern_cfg.get("uniform_appearance", True))

    rows_cfg = pattern_cfg.get("rows", {"min": 2, "max": 6})
    cols_cfg = pattern_cfg.get("cols", {"min": 2, "max": 6})
    spacing_cfg = pattern_cfg.get("spacing", {"min": 14.0, "max": 26.0})
    rot_prob = float(pattern_cfg.get("rotated_probability", 0.5))

    rows = _sample_count(rng, rows_cfg)
    cols = _sample_count(rng, cols_cfg)
    spacing = rng.uniform(float(spacing_cfg["min"]), float(spacing_cfg["max"]))
    angle = rng.uniform(0.0, math.pi * 0.5) if rng.random() < rot_prob else 0.0
    cos_a, sin_a = math.cos(angle), math.sin(angle)

    cx = width * 0.5 + rng.uniform(-10.0, 10.0)
    cy = height * 0.5 + rng.uniform(-10.0, 10.0)
    shared_rad = rng.uniform(float(rad_cfg["min"]), float(rad_cfg["max"]))
    shared_col = _sample_rgb_with_contrast(rng, pt_app, bg_rgb)
    shared_op = _sample_opacity(rng, pt_app)

    points: List[PointPrimitiveV2] = []
    for r in range(rows):
        for c in range(cols):
            lx = (c - (cols - 1) * 0.5) * spacing
            ly = (r - (rows - 1) * 0.5) * spacing
            x = cx + lx * cos_a - ly * sin_a
            y = cy + lx * sin_a + ly * cos_a
            if not p_subpixel:
                x, y = float(round(x)), float(round(y))
            if not (margin <= x <= width - margin and margin <= y <= height - margin):
                continue
            rad = shared_rad if uniform_style else rng.uniform(float(rad_cfg["min"]), float(rad_cfg["max"]))
            col = shared_col if uniform_style else _sample_rgb_with_contrast(rng, pt_app, bg_rgb)
            op = shared_op if uniform_style else _sample_opacity(rng, pt_app)
            points.append(
                PointPrimitiveV2(
                    id=f"p{len(points):03d}",
                    x=x,
                    y=y,
                    kind=p_kind,
                    role="standalone",
                    radius=rad,
                    color=col,
                    opacity=op,
                    z_order=len(points) + 1,
                )
            )
    return points


def _generate_line_grid_primitives(
    rng: random.Random,
    width: int,
    height: int,
    lines_cfg: Dict[str, Any],
    pattern_cfg: Dict[str, Any],
    ln_app: Dict[str, Any],
    bg_rgb: RGB,
) -> List[LinePrimitiveV2]:
    """Generate a straight (50%) or rotated (50%) orthogonal grid of lines clipped to margin."""
    margin = float(lines_cfg.get("margin", 8.0))
    thick_cfg = lines_cfg.get("thickness", {"min": 1.0, "max": 2.5})
    cap_style = str(lines_cfg.get("cap_style", "round"))
    min_len = float(lines_cfg.get("length", {"min": 12.0})["min"])
    uniform_style = bool(pattern_cfg.get("uniform_appearance", True))

    rows_cfg = pattern_cfg.get("rows", {"min": 2, "max": 5})
    cols_cfg = pattern_cfg.get("cols", {"min": 2, "max": 5})
    spacing_cfg = pattern_cfg.get("spacing", {"min": 16.0, "max": 30.0})
    rot_prob = float(pattern_cfg.get("rotated_probability", 0.5))

    n_rows = _sample_count(rng, rows_cfg)
    n_cols = _sample_count(rng, cols_cfg)
    spacing = rng.uniform(float(spacing_cfg["min"]), float(spacing_cfg["max"]))
    angle = rng.uniform(0.0, math.pi * 0.5) if rng.random() < rot_prob else 0.0
    cos_a, sin_a = math.cos(angle), math.sin(angle)

    cx = width * 0.5 + rng.uniform(-8.0, 8.0)
    cy = height * 0.5 + rng.uniform(-8.0, 8.0)
    half_span_x = (n_cols - 1) * 0.5 * spacing + spacing * 0.35
    half_span_y = (n_rows - 1) * 0.5 * spacing + spacing * 0.35

    shared_thick = rng.uniform(float(thick_cfg["min"]), float(thick_cfg["max"]))
    shared_col = _sample_rgb_with_contrast(rng, ln_app, bg_rgb)
    shared_op = _sample_opacity(rng, ln_app)

    lines: List[LinePrimitiveV2] = []
    xmin, ymin, xmax, ymax = margin, margin, width - margin, height - margin

    def _add_local_segment(lx1: float, ly1: float, lx2: float, ly2: float) -> None:
        wx1 = cx + lx1 * cos_a - ly1 * sin_a
        wy1 = cy + lx1 * sin_a + ly1 * cos_a
        wx2 = cx + lx2 * cos_a - ly2 * sin_a
        wy2 = cy + lx2 * sin_a + ly2 * cos_a
        clipped = _clip_line_to_rect(wx1, wy1, wx2, wy2, xmin, ymin, xmax, ymax)
        if clipped is None:
            return
        x1, y1, x2, y2 = clipped
        if math.hypot(x2 - x1, y2 - y1) < min_len:
            return
        thick = shared_thick if uniform_style else rng.uniform(float(thick_cfg["min"]), float(thick_cfg["max"]))
        col = shared_col if uniform_style else _sample_rgb_with_contrast(rng, ln_app, bg_rgb)
        op = shared_op if uniform_style else _sample_opacity(rng, ln_app)
        lines.append(
            LinePrimitiveV2(
                id=f"l{len(lines):03d}",
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                thickness=thick,
                cap_style=cap_style,
                color=col,
                opacity=op,
                z_order=len(lines) + 1,
            )
        )

    for r in range(n_rows):
        ly = (r - (n_rows - 1) * 0.5) * spacing
        _add_local_segment(-half_span_x, ly, half_span_x, ly)

    for c in range(n_cols):
        lx = (c - (n_cols - 1) * 0.5) * spacing
        _add_local_segment(lx, -half_span_y, lx, half_span_y)

    return lines


def generate_sample_spec_v2(
    sample_id: str,
    cfg: Dict[str, Any],
    split: str,
    sample_seed: int,
) -> SampleSpecV2:
    """Generate one deterministic v2 geometry sample conforming to cfg."""
    rng = random.Random(sample_seed)
    col_cfg = cfg["collection"]
    res_cfg = cfg["resolution"]
    width = int(res_cfg["width"])
    height = int(res_cfg["height"])
    channels = int(res_cfg.get("channels", 3))

    geom_cfg = cfg["geometry"]
    pts_cfg = geom_cfg.get("points", {"enabled": False})
    lines_cfg = geom_cfg.get("lines", {"enabled": False})
    rel_cfg = geom_cfg.get("relationships", {})

    allowed_rels = [str(r) for r in rel_cfg.get("allowed", ["independent"])]
    independent_only = allowed_rels == ["independent"]
    min_sep = float(rel_cfg.get("minimum_separation", 10.0))
    contact_tol = float(rel_cfg.get("contact_tolerance", 0.5))
    near_range_raw = rel_cfg.get("near_gap_range", [2.0, 6.0])
    near_gap_range = (float(near_range_raw[0]), float(near_range_raw[1]))
    max_attempts = int(rel_cfg.get("max_placement_attempts", 500))

    rend_cfg = cfg["rendering"]
    bg_cfg = rend_cfg.get("background", {"type": "solid", "color": [255, 255, 255]})
    bg_raw = bg_cfg.get("color", [255, 255, 255])
    bg_rgb: RGB = (int(bg_raw[0]), int(bg_raw[1]), int(bg_raw[2]))
    pt_app = rend_cfg.get("points_appearance", {"color_mode": "black"})
    ln_app = rend_cfg.get("lines_appearance", {"color_mode": "black"})

    target_pts = _sample_count(rng, pts_cfg.get("count", 0)) if pts_cfg.get("enabled", False) else 0
    target_lines = _sample_count(rng, lines_cfg.get("count", 0)) if lines_cfg.get("enabled", False) else 0

    lines: List[LinePrimitiveV2] = []
    points: List[PointPrimitiveV2] = []

    pattern_cfg = geom_cfg.get("pattern")
    pattern_mode = str(pattern_cfg.get("mode", "")).lower() if isinstance(pattern_cfg, dict) else ""

    if pattern_mode == "dot_grid":
        for _attempt in range(max_attempts):
            cand_pts = _generate_dot_grid_primitives(rng, width, height, pts_cfg, pattern_cfg, pt_app, bg_rgb)
            if _sample_count_ok(len(cand_pts), pts_cfg.get("count", {"min": 1, "max": 64})):
                points = cand_pts
                break
        if not points:
            raise RuntimeError(f"Failed to generate dot_grid sample {sample_id}")
    elif pattern_mode == "line_grid":
        for _attempt in range(max_attempts):
            cand_lines = _generate_line_grid_primitives(rng, width, height, lines_cfg, pattern_cfg, ln_app, bg_rgb)
            if _sample_count_ok(len(cand_lines), lines_cfg.get("count", {"min": 2, "max": 20})):
                lines = cand_lines
                break
        if not lines:
            raise RuntimeError(f"Failed to generate line_grid sample {sample_id}")

    # 1. Place lines first (harder spatial footprint than dots)
    if not pattern_mode and target_lines > 0:
        l_margin = float(lines_cfg.get("margin", 8.0))
        l_len_cfg = lines_cfg.get("length", {"min": 15.0, "max": 90.0})
        l_thick_cfg = lines_cfg.get("thickness", {"min": 1.0, "max": 3.0})
        orientation = str(lines_cfg.get("orientation", "arbitrary"))
        cap_style = str(lines_cfg.get("cap_style", "round"))
        l_subpixel = bool(lines_cfg.get("subpixel", True))
        l_zone = str(lines_cfg.get("position_zone", "random"))

        attempts = 0
        while len(lines) < target_lines and attempts < max_attempts * max(1, target_lines):
            attempts += 1
            length = rng.uniform(float(l_len_cfg["min"]), float(l_len_cfg["max"]))
            thickness = rng.uniform(float(l_thick_cfg["min"]), float(l_thick_cfg["max"]))
            angle = _sample_angle_rad(rng, orientation)
            cx, cy = _sample_point_coords(rng, width, height, l_margin, l_zone, l_subpixel)
            dx = 0.5 * length * math.cos(angle)
            dy = 0.5 * length * math.sin(angle)
            x1, y1, x2, y2 = cx - dx, cy - dy, cx + dx, cy + dy
            if not l_subpixel:
                x1, y1, x2, y2 = float(round(x1)), float(round(y1)), float(round(x2)), float(round(y2))

            lid = f"l{len(lines):03d}"
            seg = LineSegment2D(x1=x1, y1=y1, x2=x2, y2=y2, id=lid)
            if not line_within_bounds(seg, width, height, margin=l_margin):
                continue
            if seg.length < float(l_len_cfg["min"]) * 0.95:
                continue

            # For explicit intersection placement when allowed and independent is not required
            if independent_only and not _is_line_independent(
                seg, thickness, lines, points, min_sep, near_max=near_gap_range[1]
            ):
                continue

            lines.append(
                LinePrimitiveV2(
                    id=lid,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    thickness=thickness,
                    cap_style=cap_style,
                    color=_sample_rgb_with_contrast(rng, ln_app, bg_rgb),
                    opacity=_sample_opacity(rng, ln_app),
                    z_order=len(lines) + 1,
                )
            )

        if len(lines) < target_lines:
            raise RuntimeError(
                f"Failed to place {target_lines} lines in sample {sample_id} "
                f"(placed {len(lines)}, allowed={allowed_rels}, min_sep={min_sep})"
            )

    # 2. Place points (optionally honoring requested relationship mode when lines exist)
    if not pattern_mode and target_pts > 0:
        p_margin = float(pts_cfg.get("margin", 8.0))
        p_kind = str(pts_cfg.get("kind", "explicit"))
        p_zone = str(pts_cfg.get("position_zone", "random"))
        p_subpixel = bool(pts_cfg.get("subpixel", True))
        p_rad_cfg = pts_cfg.get("radius", {"min": 1.0, "max": 5.0})

        non_indep = [r for r in allowed_rels if r != "independent"]
        attempts = 0
        while len(points) < target_pts and attempts < max_attempts * max(1, target_pts):
            attempts += 1
            radius = rng.uniform(float(p_rad_cfg["min"]), float(p_rad_cfg["max"]))
            pid = f"p{len(points):03d}"

            # If non-independent relationships are requested and lines exist, place the first point
            # according to a randomly chosen allowed relationship to guarantee representation.
            forced_rel: Optional[str] = None
            if len(lines) > 0 and non_indep and len(points) == 0:
                forced_rel = rng.choice(allowed_rels)

            if forced_rel == "endpoint_contact":
                ref_line = rng.choice(lines)
                end_xy = rng.choice([(ref_line.x1, ref_line.y1), (ref_line.x2, ref_line.y2)])
                x, y = end_xy
            elif forced_rel == "overlap":
                ref_line = rng.choice(lines)
                t = rng.uniform(0.2, 0.8)
                x = ref_line.x1 + t * (ref_line.x2 - ref_line.x1)
                y = ref_line.y1 + t * (ref_line.y2 - ref_line.y1)
            elif forced_rel == "near_contact":
                ref_line = rng.choice(lines)
                t = rng.uniform(0.2, 0.8)
                bx = ref_line.x1 + t * (ref_line.x2 - ref_line.x1)
                by = ref_line.y1 + t * (ref_line.y2 - ref_line.y1)
                ang = math.atan2(ref_line.y2 - ref_line.y1, ref_line.x2 - ref_line.x1) + rng.choice([math.pi / 2, -math.pi / 2])
                gap = rng.uniform(near_gap_range[0], near_gap_range[1])
                offset = radius + 0.5 * ref_line.thickness + gap
                x = bx + offset * math.cos(ang)
                y = by + offset * math.sin(ang)
                if not (p_margin <= x <= width - p_margin and p_margin <= y <= height - p_margin):
                    continue
            elif forced_rel == "intersection" and len(lines) >= 2:
                inter_pt = None
                for i in range(len(lines)):
                    for j in range(i + 1, len(lines)):
                        res = segment_intersection(lines[i].to_segment(), lines[j].to_segment())
                        if res is not None:
                            inter_pt = (res[0], res[1])
                            break
                    if inter_pt is not None:
                        break
                if inter_pt is not None:
                    x, y = inter_pt
                else:
                    x, y = _sample_point_coords(rng, width, height, p_margin, p_zone, p_subpixel)
            else:
                x, y = _sample_point_coords(rng, width, height, p_margin, p_zone, p_subpixel)

            pt = Point2D(x=x, y=y, id=len(points))
            if independent_only and not _is_point_independent(
                pt, radius, points, lines, min_sep, near_max=near_gap_range[1]
            ):
                continue

            points.append(
                PointPrimitiveV2(
                    id=pid,
                    x=x,
                    y=y,
                    kind=p_kind,
                    role="standalone",
                    radius=radius,
                    color=_sample_rgb_with_contrast(rng, pt_app, bg_rgb),
                    opacity=_sample_opacity(rng, pt_app),
                    z_order=len(lines) + len(points) + 1,
                )
            )

        if len(points) < target_pts:
            raise RuntimeError(
                f"Failed to place {target_pts} points in sample {sample_id} "
                f"(placed {len(points)}, allowed={allowed_rels}, min_sep={min_sep})"
            )

    relationships, updated_points = _resolve_relationships(
        points=points,
        lines=lines,
        contact_tol=contact_tol,
        near_gap_range=near_gap_range,
    )

    deg_cfg = dict(cfg.get("degradation", {}))
    deg_cfg.setdefault("enabled", False)
    deg_cfg.setdefault("blur_sigma", 0.0)
    deg_cfg.setdefault("noise_std", 0.0)
    deg_cfg.setdefault("jpeg_quality", None)
    deg_cfg.setdefault("fade_factor", 1.0)

    return SampleSpecV2(
        sample_id=sample_id,
        collection=str(col_cfg["name"]),
        config_id=str(col_cfg["config_id"]),
        split=split,
        milestone=str(col_cfg["milestone"]),
        seed=sample_seed,
        width=width,
        height=height,
        channels=channels,
        geometry_type=_derive_geometry_type(len(updated_points), len(lines)),
        points=updated_points,
        lines=lines,
        relationships=relationships,
        background_type=str(bg_cfg.get("type", "solid")),
        background_color=bg_rgb,
        antialiasing=bool(rend_cfg.get("antialiasing", True)),
        supersampling=int(rend_cfg.get("supersampling", 4)),
        degradation=deg_cfg,
    )


def build_annotation_v2(spec: SampleSpecV2, relative_image_path: str) -> Dict[str, Any]:
    """Serialize a SampleSpecV2 to the universal schema v2 JSON dictionary."""
    active_heads: List[str] = []
    if spec.points:
        active_heads.append("point")
    if spec.lines:
        active_heads.append("line")

    return {
        "schema_version": "2.0",
        "sample_id": spec.sample_id,
        "collection": spec.collection,
        "config_id": spec.config_id,
        "split": spec.split,
        "milestone": spec.milestone,
        "seed": int(spec.seed),
        "image": {
            "path": relative_image_path,
            "width": int(spec.width),
            "height": int(spec.height),
            "channels": int(spec.channels),
            "color_space": "RGB" if spec.channels == 3 else "L",
        },
        "geometry": {
            "type": spec.geometry_type,
            "points": [p.to_dict() for p in spec.points],
            "lines": [l.to_dict() for l in spec.lines],
            "curves": [],
            "relationships": spec.relationships,
        },
        "rendering": {
            "background_type": spec.background_type,
            "background_color": [int(c) for c in spec.background_color],
            "antialiasing": bool(spec.antialiasing),
            "supersampling": int(spec.supersampling),
        },
        "degradation": dict(spec.degradation),
        "targets": {
            "point_count": len(spec.points),
            "line_count": len(spec.lines),
            "curve_count": 0,
            "active_heads": active_heads,
        },
    }


def load_annotation_unified(path: Path) -> Dict[str, Any]:
    """Read either a v1 or v2 annotation JSON file and normalize key fields."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if str(raw.get("schema_version", "1.0")) == "2.0":
        return raw

    # Normalize v1 into a v2-compatible view without modifying disk files
    width = int(raw["image_width"])
    height = int(raw["image_height"])
    channels = int(raw.get("image_channels", 1))
    norm_points = []
    for idx, p in enumerate(raw.get("geometry", {}).get("points", [])):
        pid = p.get("id", idx)
        pid_str = pid if isinstance(pid, str) else f"p{int(pid):03d}"
        norm_points.append(
            {
                "id": pid_str,
                "x": float(p["x"]),
                "y": float(p["y"]),
                "kind": "explicit",
                "role": "standalone",
                "radius": float(p.get("radius", 2.0)),
                "color": list(p.get("color", [0, 0, 0])),
                "opacity": 1.0,
                "z_order": idx + 1,
            }
        )

    bg_raw = raw.get("rendering", {}).get("background", 255)
    bg_rgb = list(bg_raw) if isinstance(bg_raw, list) else [int(bg_raw)] * 3

    return {
        "schema_version": "1.0",
        "sample_id": raw["sample_id"],
        "collection": "legacy_v1",
        "config_id": f"stage_{raw.get('stage', 1)}",
        "split": "unknown",
        "milestone": "M01",
        "seed": int(raw.get("seed", 0)),
        "image": {
            "path": raw.get("image", ""),
            "width": width,
            "height": height,
            "channels": channels,
            "color_space": "RGB" if channels == 3 else "L",
        },
        "geometry": {
            "type": raw.get("geometry", {}).get("type", "point"),
            "points": norm_points,
            "lines": [],
            "curves": raw.get("geometry", {}).get("curves", []),
            "relationships": [],
        },
        "rendering": {
            "background_type": "solid",
            "background_color": bg_rgb,
            "antialiasing": True,
            "supersampling": int(raw.get("rendering", {}).get("supersampling", 4)),
        },
        "degradation": {
            "enabled": False,
            "blur_sigma": 0.0,
            "noise_std": 0.0,
            "jpeg_quality": None,
            "fade_factor": 1.0,
        },
        "targets": {
            "point_count": len(norm_points),
            "line_count": 0,
            "curve_count": 0,
            "active_heads": ["point"] if norm_points else [],
        },
    }


def save_manifest_v2(
    split_dir: Path,
    collection: str,
    config_id: str,
    split: str,
    seed_base: int,
    seed_end: int,
    entries: List[Dict[str, Any]],
) -> Path:
    manifest = {
        "schema_version": "2.0",
        "collection": collection,
        "config_id": config_id,
        "split": split,
        "seed_base": int(seed_base),
        "seed_end": int(seed_end),
        "count": len(entries),
        "samples": entries,
    }
    out_path = split_dir / "manifest.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return out_path


def save_split_summary_v2(split_dir: Path, annotations: List[Dict[str, Any]]) -> Path:
    """Write distribution histograms for point/line counts, angles, and relationships."""
    point_counts: Dict[str, int] = {}
    line_counts: Dict[str, int] = {}
    rel_counts: Dict[str, int] = {}
    angle_buckets: Dict[str, int] = {"0-45": 0, "45-90": 0, "90-135": 0, "135-180": 0}
    seeds: List[int] = []

    for ann in annotations:
        seeds.append(int(ann["seed"]))
        pc = str(ann["targets"]["point_count"])
        lc = str(ann["targets"]["line_count"])
        point_counts[pc] = point_counts.get(pc, 0) + 1
        line_counts[lc] = line_counts.get(lc, 0) + 1

        rels = ann["geometry"]["relationships"]
        if not rels:
            rel_counts["independent"] = rel_counts.get("independent", 0) + 1
        else:
            for r in rels:
                rtype = r["type"]
                rel_counts[rtype] = rel_counts.get(rtype, 0) + 1

        for ln in ann["geometry"]["lines"]:
            ang = float(ln["angle_deg"])
            if ang < 45:
                angle_buckets["0-45"] += 1
            elif ang < 90:
                angle_buckets["45-90"] += 1
            elif ang < 135:
                angle_buckets["90-135"] += 1
            else:
                angle_buckets["135-180"] += 1

    summary = {
        "schema_version": "2.0",
        "total_samples": len(annotations),
        "unique_seeds": len(set(seeds)),
        "point_count_histogram": dict(sorted(point_counts.items(), key=lambda kv: int(kv[0]))),
        "line_count_histogram": dict(sorted(line_counts.items(), key=lambda kv: int(kv[0]))),
        "relationship_histogram": rel_counts,
        "line_angle_histogram": angle_buckets,
    }
    out_path = split_dir / "split_summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return out_path
