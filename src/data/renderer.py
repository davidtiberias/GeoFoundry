"""Supersampled antialiased Pillow raster renderer for geometric primitives."""

from typing import Any, Dict

from PIL import Image, ImageDraw

from src.data.geometry_factory import GeneratedSampleSpec


def render_geometry(spec: GeneratedSampleSpec, rendering_cfg: Dict[str, Any]) -> Image.Image:
    """Render a GeneratedSampleSpec into a grayscale ('L') PIL Image.

    Uses supersampling + LANCZOS downsampling when antialiasing is enabled so
    subpixel coordinates and small radii render cleanly.
    """
    antialias = bool(rendering_cfg.get("antialiasing", True))
    scale = int(rendering_cfg.get("supersampling", 4)) if antialias else 1
    scale = max(1, scale)

    hi_w = spec.width * scale
    hi_h = spec.height * scale
    canvas = Image.new("L", (hi_w, hi_h), color=spec.background_value)
    draw = ImageDraw.Draw(canvas)

    for pt, radius, fg_val in zip(spec.points, spec.point_radii, spec.foreground_values):
        cx = pt.x * scale
        cy = pt.y * scale
        r = radius * scale
        bbox = [cx - r, cy - r, cx + r, cy + r]
        draw.ellipse(bbox, fill=int(fg_val))

    if scale > 1:
        resample = getattr(Image, "Resampling", Image).LANCZOS
        canvas = canvas.resize((spec.width, spec.height), resample=resample)

    return canvas
