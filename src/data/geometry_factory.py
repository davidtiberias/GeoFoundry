"""Procedural geometry factory for synthetic training, validation, and test splits."""

from dataclasses import dataclass
from typing import Any, Dict, List
import random

from src.geometry.point import Point2D


@dataclass(frozen=True)
class GeneratedSampleSpec:
    """Mathematical ground-truth specification before rasterization."""

    sample_id: str
    stage: int
    geometry_type: str
    width: int
    height: int
    points: List[Point2D]
    point_radii: List[float]
    foreground_values: List[int]
    background_value: int
    seed: int


def generate_single_point_spec(
    sample_id: str,
    dataset_cfg: Dict[str, Any],
    sample_seed: int,
) -> GeneratedSampleSpec:
    """Generate one deterministic Stage 01 single-point geometry specification."""
    rng = random.Random(sample_seed)
    width = int(dataset_cfg["resolution"]["width"])
    height = int(dataset_cfg["resolution"]["height"])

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
    fg_val = rng.randint(int(fg_cfg["min"]), int(fg_cfg["max"]))
    bg_val = int(rend_cfg["background"])

    return GeneratedSampleSpec(
        sample_id=sample_id,
        stage=int(dataset_cfg["stage"]),
        geometry_type=str(geom_cfg["type"]),
        width=width,
        height=height,
        points=[Point2D(x=x, y=y, id=0)],
        point_radii=[radius],
        foreground_values=[fg_val],
        background_value=bg_val,
        seed=sample_seed,
    )
