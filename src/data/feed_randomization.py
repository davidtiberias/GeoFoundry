"""Exact geometric and light photometric randomization for non-monotonous training feeds.

All transforms operate on inverted float32 image tensors in [0, 1] where 0 = white background
and 1 = dark foreground ink, while updating point/line coordinates mathematically.
"""

import random
from typing import Tuple

import torch


def _hflip_coords(pts: torch.Tensor, lines: torch.Tensor, width: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_x = float(width - 1)
    if pts.numel() > 0:
        pts = pts.clone()
        pts[:, 0] = max_x - pts[:, 0]
    if lines.numel() > 0:
        lines = lines.clone()
        lines[:, 0] = max_x - lines[:, 0]
        lines[:, 2] = max_x - lines[:, 2]
    return pts, lines


def _vflip_coords(pts: torch.Tensor, lines: torch.Tensor, height: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_y = float(height - 1)
    if pts.numel() > 0:
        pts = pts.clone()
        pts[:, 1] = max_y - pts[:, 1]
    if lines.numel() > 0:
        lines = lines.clone()
        lines[:, 1] = max_y - lines[:, 1]
        lines[:, 3] = max_y - lines[:, 3]
    return pts, lines


def _rot90_ccw_coords(
    pts: torch.Tensor,
    lines: torch.Tensor,
    width: int,
    height: int,
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate coordinates to match torch.rot90(img, k, dims=(1, 2)) exactly."""
    k = k % 4
    w, h = width, height
    for _ in range(k):
        max_x = float(w - 1)
        if pts.numel() > 0:
            new_x = pts[:, 1].clone()
            new_y = max_x - pts[:, 0]
            pts = torch.stack([new_x, new_y], dim=1)
        if lines.numel() > 0:
            nx1 = lines[:, 1].clone()
            ny1 = max_x - lines[:, 0]
            nx2 = lines[:, 3].clone()
            ny2 = max_x - lines[:, 2]
            lines = torch.stack([nx1, ny1, nx2, ny2], dim=1)
        w, h = h, w
    return pts, lines


def apply_randomized_feed(
    img_tensor: torch.Tensor,
    gt_points: torch.Tensor,
    gt_lines: torch.Tensor,
    allow_rot90: bool = True,
    allow_photometric: bool = True,
    noise_prob: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply random flips, 90-deg rotations (square images), and mild ink/noise jitter.

    Preserves exact mathematical alignment between ``img_tensor`` (C, H, W) and coordinates.
    """
    _c, h, w = img_tensor.shape

    # 1. Exact geometric transforms
    if random.random() < 0.5:
        img_tensor = torch.flip(img_tensor, dims=(2,))
        gt_points, gt_lines = _hflip_coords(gt_points, gt_lines, w)

    if random.random() < 0.5:
        img_tensor = torch.flip(img_tensor, dims=(1,))
        gt_points, gt_lines = _vflip_coords(gt_points, gt_lines, h)

    if allow_rot90 and h == w:
        k = random.randint(0, 3)
        if k > 0:
            img_tensor = torch.rot90(img_tensor, k, dims=(1, 2)).contiguous()
            gt_points, gt_lines = _rot90_ccw_coords(gt_points, gt_lines, w, h, k)

    # 2. Mild photometric variation in inverted [0, 1] space (0 = white bg, 1 = black ink)
    if allow_photometric:
        img_tensor = img_tensor.clone()
        if random.random() < 0.5:
            # Uniform intensity fade (keeps contrast strong: 0.65..1.0)
            scale = random.uniform(0.65, 1.0)
            img_tensor = img_tensor * scale
        if _c == 3 and random.random() < 0.3:
            # Subtle per-channel tint so black primitives vary across dark hues
            tint = torch.tensor(
                [random.uniform(0.5, 1.0), random.uniform(0.5, 1.0), random.uniform(0.5, 1.0)],
                dtype=img_tensor.dtype,
            ).view(3, 1, 1)
            img_tensor = img_tensor * tint
        if random.random() < noise_prob:
            std = random.uniform(0.005, 0.03)
            img_tensor = img_tensor + torch.randn_like(img_tensor) * std
        img_tensor = torch.clamp(img_tensor, 0.0, 1.0)

    return img_tensor, gt_points, gt_lines
