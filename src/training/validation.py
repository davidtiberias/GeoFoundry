"""Validation loop computing loss and Stage 01 / 01B point localization metrics."""

from typing import Any, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import (
    evaluate_multi_point_batch,
    evaluate_single_point_batch,
    summarize_multi_point_metrics,
    summarize_stage_01_metrics,
)


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    confidence_threshold: float = 0.3,
    tolerance_px: float = 2.0,
    multi_point: bool = False,
    min_peak_distance: int = 5,
) -> Dict[str, Any]:
    """Run validation over a DataLoader and return aggregated metrics + sample records."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    records: List[Dict[str, Any]] = []

    for batch in loader:
        images = batch["image"].to(device)
        targets = batch.get("target_heatmap", batch.get("point_heatmap")).to(device)
        gt_raw = batch["gt_points"]
        gt_points = [g.numpy() for g in gt_raw] if isinstance(gt_raw, list) else gt_raw.numpy()
        sample_ids = batch["sample_id"]

        preds = model(images)
        loss = criterion(preds, targets)
        total_loss += float(loss.item())
        num_batches += 1

        heatmaps_np = preds.squeeze(1).cpu().numpy()
        has_non_single = any(len(g) != 1 for g in gt_points)
        if multi_point or has_non_single:
            batch_records = evaluate_multi_point_batch(
                pred_heatmaps=heatmaps_np,
                gt_points_list=gt_points,
                sample_ids=sample_ids,
                confidence_threshold=confidence_threshold,
                tolerance_px=tolerance_px,
                min_peak_distance=min_peak_distance,
            )
        else:
            batch_records = evaluate_single_point_batch(
                pred_heatmaps=heatmaps_np,
                gt_points=gt_points,
                sample_ids=sample_ids,
                confidence_threshold=confidence_threshold,
                tolerance_px=tolerance_px,
            )
        records.extend(batch_records)

    use_multi_summary = multi_point or any("gt_count" in r for r in records)
    summary = summarize_multi_point_metrics(records) if use_multi_summary else summarize_stage_01_metrics(records)
    summary["val_loss"] = total_loss / max(1, num_batches)
    return {"summary": summary, "records": records}
