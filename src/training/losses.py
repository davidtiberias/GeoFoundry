"""Loss functions for heatmap-based keypoint detection."""

import torch
import torch.nn as nn


class HeatmapMSELoss(nn.Module):
    """Mean-squared error between predicted and ground-truth spatial heatmaps."""

    def __init__(self) -> None:
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred_heatmap: torch.Tensor, target_heatmap: torch.Tensor) -> torch.Tensor:
        return self.mse(pred_heatmap, target_heatmap)
