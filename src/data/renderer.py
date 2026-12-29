"""Supersampled antialiased Pillow raster renderer for geometric primitives."""

from typing import Any, Dict

from PIL import Image, ImageDraw

from src.data.geometry_factory import GeneratedSampleSpec


def render_geometry(spec: GeneratedSampleSpec, rendering_cfg: Dict[str, Any]) -> Image.Image:
    """Render a GeneratedSampleSpec into a grayscale ('L') or RGB ('RGB') PIL Image."""
    antialias = bool(rendering_cfg.get("antialiasing", True))
    scale = int(rendering_cfg.get("supersampling", 4)) if antialias else 1
    scale = max(1, scale)

    mode = "RGB" if spec.channels == 3 else "L"
    hi_w = spec.width * scale
    hi_h = spec.height * scale
    canvas = Image.new(mode, (hi_w, hi_h), color=spec.background_value)
    draw = ImageDraw.Draw(canvas)

    for pt, radius, fg_val in zip(spec.points, spec.point_radii, spec.foreground_values):
        cx = pt.x * scale
        cy = pt.y * scale
        r = radius * scale
        bbox = [cx - r, cy - r, cx + r, cy + r]
        fill = tuple(int(c) for c in fg_val) if isinstance(fg_val, (list, tuple)) else int(fg_val)
        draw.ellipse(bbox, fill=fill)

    if scale > 1:
        resample = getattr(Image, "Resampling", Image).LANCZOS
        canvas = canvas.resize((spec.width, spec.height), resample=resample)

    return canvas
