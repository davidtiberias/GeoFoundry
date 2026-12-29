"""Immutable model checkpoint saving and loading."""

from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, Any],
    path: Path,
) -> None:
    """Save model state_dict, optimizer state, epoch, and metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path: Path, model: nn.Module, device: str = "cpu") -> Dict[str, Any]:
    """Load model weights from a checkpoint file."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return ckpt
