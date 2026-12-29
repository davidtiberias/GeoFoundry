"""Line prediction head for shared-encoder GeoMind models."""

import torch
import torch.nn as nn


class LineHead(nn.Module):
    """Projects shared spatial features to line mask (ch 0) and endpoint heatmap (ch 1) in [0, 1]."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        mid = max(4, in_channels // 2)
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, 2, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)
