"""Procedural geometry factory for synthetic training, validation, and test splits."""

from dataclasses import dataclass
import math
import random
from typing import Any, Dict, List, Tuple, Union

from src.geometry.point import Point2D


ColorValue = Union[int, Tuple[int, int, int]]


@dataclass(frozen=True)
class GeneratedSampleSpec:
    """Mathematical ground-truth specification before rasterization."""

    sample_id: str
    stage: int
    geometry_type: str
    width: int
    height: int
    channels: int
    points: List[Point2D]
    point_radii: List[float]
    foreground_values: List[ColorValue]
    background_value: ColorValue
    seed: int


def _sample_color(rng: random.Random, colors_cfg: Dict[str, Any], channels: int) -> ColorValue:
    mode = str(colors_cfg.get("mode", "black")).lower()
    if mode == "black":
        rgb = (0, 0, 0)
    elif mode == "grayscale":
        v = rng.randint(int(colors_cfg.get("min", 0)), int(colors_cfg.get("max", 160)))
        rgb = (v, v, v)
    elif mode == "palette":
        palette = colors_cfg.get("values", [[0, 0, 0]])
        chosen = rng.choice(palette)
        rgb = (int(chosen[0]), int(chosen[1]), int(chosen[2]))
    elif mode == "rgb":
        cmin = int(colors_cfg.get("min", 0))
        cmax = int(colors_cfg.get("max", 220))
        rgb = (rng.randint(cmin, cmax), rng.randint(cmin, cmax), rng.randint(cmin, cmax))
    else:
        raise ValueError(f"Unsupported color mode: {mode}")

    return rgb if channels == 3 else int(round(sum(rgb) / 3.0))


def generate_single_point_spec(
    sample_id: str,
    dataset_cfg: Dict[str, Any],
    sample_seed: int,
) -> GeneratedSampleSpec:
    """Generate one deterministic Stage 01 single-point geometry specification."""
    rng = random.Random(sample_seed)
    res_cfg = dataset_cfg["resolution"]
    width = int(res_cfg["width"])
    height = int(res_cfg["height"])
    channels = int(res_cfg.get("channels", 1))

    geom_cfg = dataset_cfg["geometry"]
    pos_cfg = geom_cfg["position"]
    margin = float(pos_cfg.get("margin", 8))
    subpixel = bool(pos_cfg.get("subpixel", True))

    if pos_cfg.get("random", True):
        x = rng.uniform(margin, width - margin)
        y = rng.uniform(margin, height - margin)
        if not subpixel:
            x = float(round(x))
            y = float(round(y))
    else:
        x = width / 2.0
        y = height / 2.0

    rad_cfg = geom_cfg["radius"]
    radius = rng.uniform(float(rad_cfg["min"]), float(rad_cfg["max"]))

    rend_cfg = dataset_cfg["rendering"]
    fg_cfg = rend_cfg["foreground"]
    fg_val: ColorValue = rng.randint(int(fg_cfg["min"]), int(fg_cfg["max"]))
    if channels == 3:
        fg_val = (fg_val, fg_val, fg_val)
    raw_bg = rend_cfg["background"]
    bg_val: ColorValue = (
        (int(raw_bg[0]), int(raw_bg[1]), int(raw_bg[2]))
        if isinstance(raw_bg, (list, tuple))
        else int(raw_bg)
    )

    return GeneratedSampleSpec(
        sample_id=sample_id,
        stage=int(dataset_cfg["stage"]),
        geometry_type=str(geom_cfg["type"]),
        width=width,
        height=height,
        channels=channels,
        points=[Point2D(x=x, y=y, id=0)],
        point_radii=[radius],
        foreground_values=[fg_val],
        background_value=bg_val,
        seed=sample_seed,
    )


def generate_point_collection_spec(
    sample_id: str,
    dataset_cfg: Dict[str, Any],
    sample_seed: int,
) -> GeneratedSampleSpec:
    """Generate a Stage 01B variable-count independent point collection specification."""
    rng = random.Random(sample_seed)
    res_cfg = dataset_cfg["resolution"]
    width = int(res_cfg["width"])
    height = int(res_cfg["height"])
    channels = int(res_cfg.get("channels", 3))

    geom_cfg = dataset_cfg["geometry"]
    count_cfg = geom_cfg["count"]
    if isinstance(count_cfg, dict):
        target_count = rng.randint(int(count_cfg["min"]), int(count_cfg["max"]))
    else:
        target_count = int(count_cfg)

    pos_cfg = geom_cfg["position"]
    margin = float(pos_cfg.get("margin", 8))
    subpixel = bool(pos_cfg.get("subpixel", True))
    min_sep = float(pos_cfg.get("minimum_separation", 0.0))

    rad_cfg = geom_cfg["radius"]
    rend_cfg = dataset_cfg["rendering"]
    colors_cfg = rend_cfg.get("colors", {"mode": "black"})
    raw_bg = rend_cfg.get("background", [255, 255, 255] if channels == 3 else 255)
    bg_val: ColorValue = (
        (int(raw_bg[0]), int(raw_bg[1]), int(raw_bg[2]))
        if isinstance(raw_bg, (list, tuple))
        else int(raw_bg)
    )

    points: List[Point2D] = []
    radii: List[float] = []
    colors: List[ColorValue] = []

    max_attempts = max(200, target_count * 100)
    attempts = 0
    while len(points) < target_count and attempts < max_attempts:
        attempts += 1
        x = rng.uniform(margin, width - margin)
        y = rng.uniform(margin, height - margin)
        if not subpixel:
            x = float(round(x))
            y = float(round(y))

        if min_sep > 0.0 and any(math.hypot(x - p.x, y - p.y) < min_sep for p in points):
            continue

        pt_id = len(points)
        points.append(Point2D(x=x, y=y, id=pt_id))
        radii.append(rng.uniform(float(rad_cfg["min"]), float(rad_cfg["max"])))
        colors.append(_sample_color(rng, colors_cfg, channels))

    return GeneratedSampleSpec(
        sample_id=sample_id,
        stage=int(dataset_cfg["stage"]),
        geometry_type=str(geom_cfg["type"]),
        width=width,
        height=height,
        channels=channels,
        points=points,
        point_radii=radii,
        foreground_values=colors,
        background_value=bg_val,
        seed=sample_seed,
    )
