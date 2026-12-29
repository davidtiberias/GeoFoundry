"""Controlled visual degradation and augmentation for synthetic raster images."""

from typing import Any, Dict
import random

import numpy as np
from PIL import Image, ImageFilter


def apply_augmentation(
    image: Image.Image,
    aug_cfg: Dict[str, Any],
    seed: int,
) -> Image.Image:
    """Apply optional blur and Gaussian pixel noise without altering coordinates."""
    if not aug_cfg or not bool(aug_cfg.get("enabled", False)):
        return image

    out = image
    blur_sigma = float(aug_cfg.get("blur_sigma", 0.0))
    if blur_sigma > 0.0:
        out = out.filter(ImageFilter.GaussianBlur(radius=blur_sigma))

    noise_std = float(aug_cfg.get("noise_std", 0.0))
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        arr = np.asarray(out, dtype=np.float32)
        noise = rng.normal(loc=0.0, scale=noise_std, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
        out = Image.fromarray(arr, mode="L")

    return out
