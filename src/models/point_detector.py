"""GeoMind Point-001: End-to-end single-point heatmap detector."""

import torch
import torch.nn as nn

from src.models.encoder import ConvEncoder
from src.models.keypoint_head import KeypointHeatmapHead


class PointDetector(nn.Module):
    """Combines ConvEncoder and KeypointHeatmapHead for 128x128 -> 128x128 detection."""

    def __init__(self, in_channels: int = 1, base_channels: int = 16) -> None:
        super().__init__()
        self.encoder = ConvEncoder(in_channels=in_channels, base_channels=base_channels)
        self.head = KeypointHeatmapHead(in_channels=self.encoder.out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.head(features)
