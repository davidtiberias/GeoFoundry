"""Supersampled antialiased Pillow renderer for GeoFoundry v2 (points + lines + opacity + degradation)."""

import io
import math
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.data.v2_generator import SampleSpecV2


def _draw_line_with_round_caps(
    draw: ImageDraw.ImageDraw,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    thickness: float,
    color_rgba: Tuple[int, int, int, int],
    cap_style: str,
) -> None:
    """Draw a vector segment with exact float thickness and optional round caps."""
    width_int = max(1, int(round(thickness)))
    draw.line([(x1, y1), (x2, y2)], fill=color_rgba, width=width_int)
    if cap_style == "round":
        r = thickness * 0.5
        if r >= 0.5:
            draw.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=color_rgba)
            draw.ellipse([x2 - r, y2 - r, x2 + r, y2 + r], fill=color_rgba)


def apply_degradation_v2(image: Image.Image, degradation_cfg: dict, seed: int) -> Image.Image:
    """Apply controlled visual degradations while preserving image mode ('RGB' or 'L')."""
    if not degradation_cfg or not bool(degradation_cfg.get("enabled", False)):
        return image

    orig_mode = image.mode
    out = image

    fade = float(degradation_cfg.get("fade_factor", 1.0))
    if 0.0 < fade < 1.0:
        arr = np.asarray(out, dtype=np.float32)
        arr = 255.0 - (255.0 - arr) * fade
        out = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode=orig_mode)

    blur_sigma = float(degradation_cfg.get("blur_sigma", 0.0))
    if blur_sigma > 0.0:
        out = out.filter(ImageFilter.GaussianBlur(radius=blur_sigma))

    noise_std = float(degradation_cfg.get("noise_std", 0.0))
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        arr = np.asarray(out, dtype=np.float32)
        noise = rng.normal(loc=0.0, scale=noise_std, size=arr.shape).astype(np.float32)
        out = Image.fromarray(np.clip(arr + noise, 0.0, 255.0).astype(np.uint8), mode=orig_mode)

    jpeg_q = degradation_cfg.get("jpeg_quality")
    if jpeg_q is not None:
        buf = io.BytesIO()
        out.convert("RGB" if orig_mode == "RGB" else "L").save(buf, format="JPEG", quality=int(jpeg_q))
        buf.seek(0)
        with Image.open(buf) as decoded:
            out = decoded.convert(orig_mode)

    return out


def render_sample_v2(spec: SampleSpecV2) -> Image.Image:
    """Render a SampleSpecV2 honoring z_order, opacity, round caps, and antialiasing."""
    scale = max(1, int(spec.supersampling)) if spec.antialiasing else 1
    hi_w = spec.width * scale
    hi_h = spec.height * scale

    bg_rgba = (spec.background_color[0], spec.background_color[1], spec.background_color[2], 255)
    base = Image.new("RGBA", (hi_w, hi_h), color=bg_rgba)

    drawables = []
    for ln in spec.lines:
        drawables.append((ln.z_order, "line", ln))
    for pt in spec.points:
        drawables.append((pt.z_order, "point", pt))
    drawables.sort(key=lambda item: item[0])

    for _z, kind, obj in drawables:
        alpha = max(0, min(255, int(round(obj.opacity * 255.0))))
        col = (int(obj.color[0]), int(obj.color[1]), int(obj.color[2]), alpha)

        # Alpha-composite per primitive so overlapping semi-transparent primitives blend accurately
        layer = Image.new("RGBA", (hi_w, hi_h), color=(0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        if kind == "line":
            _draw_line_with_round_caps(
                draw,
                obj.x1 * scale,
                obj.y1 * scale,
                obj.x2 * scale,
                obj.y2 * scale,
                obj.thickness * scale,
                col,
                obj.cap_style,
            )
        else:
            cx, cy, r = obj.x * scale, obj.y * scale, obj.radius * scale
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)

        base = Image.alpha_composite(base, layer)

    target_mode = "RGB" if spec.channels == 3 else "L"
    out = base.convert(target_mode)

    if scale > 1:
        resample = getattr(Image, "Resampling", Image).LANCZOS
        out = out.resize((spec.width, spec.height), resample=resample)

    out = apply_degradation_v2(out, spec.degradation, seed=spec.seed)
    return out
