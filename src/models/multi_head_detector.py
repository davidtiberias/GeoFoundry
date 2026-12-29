"""GeoMind Multi-Head Detector: single shared encoder with point and line heads."""

from typing import Dict

import torch
import torch.nn as nn

from src.models.encoder import ConvEncoder
from src.models.keypoint_head import KeypointHeatmapHead
from src.models.line_head import LineHead


class MultiHeadGeoDetector(nn.Module):
    """Shared visual encoder outputting point heatmap, line mask, and endpoint heatmap."""

    def __init__(self, in_channels: int = 3, base_channels: int = 16) -> None:
        super().__init__()
        self.encoder = ConvEncoder(in_channels=in_channels, base_channels=base_channels)
        self.point_head = KeypointHeatmapHead(in_channels=self.encoder.out_channels)
        self.line_head = LineHead(in_channels=self.encoder.out_channels)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.encoder(x)
        line_out = self.line_head(features)
        return {
            "point_heatmap": self.point_head(features),
            "line_mask": line_out[:, 0:1],
            "endpoint_heatmap": line_out[:, 1:2],
        }
