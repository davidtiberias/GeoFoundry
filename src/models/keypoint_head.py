"""Keypoint probability heatmap head."""

import torch
import torch.nn as nn


class KeypointHeatmapHead(nn.Module):
    """Projects spatial features to a single-channel probability heatmap in [0, 1]."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)
