"""Validation loop computing loss and Stage 01 point localization metrics."""

from typing import Any, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import evaluate_single_point_batch, summarize_stage_01_metrics


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    confidence_threshold: float = 0.3,
    tolerance_px: float = 2.0,
) -> Dict[str, Any]:
    """Run validation over a DataLoader and return aggregated metrics + sample records."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    records: List[Dict[str, Any]] = []

    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["target_heatmap"].to(device)
        gt_points = batch["gt_points"].numpy()
        sample_ids = batch["sample_id"]

        preds = model(images)
        loss = criterion(preds, targets)
        total_loss += float(loss.item())
        num_batches += 1

        batch_records = evaluate_single_point_batch(
            pred_heatmaps=preds.squeeze(1).cpu().numpy(),
            gt_points=gt_points,
            sample_ids=sample_ids,
            confidence_threshold=confidence_threshold,
            tolerance_px=tolerance_px,
        )
        records.extend(batch_records)

    summary = summarize_stage_01_metrics(records)
    summary["val_loss"] = total_loss / max(1, num_batches)
    return {"summary": summary, "records": records}
