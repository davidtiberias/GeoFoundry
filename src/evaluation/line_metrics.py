"""Objective line detection metrics (IoU, Dice, endpoint matching)."""

from typing import Any, Dict, List, Sequence

import numpy as np


def compute_mask_iou(pred_mask: np.ndarray, target_mask: np.ndarray, threshold: float = 0.5) -> float:
    """Compute binary Intersection-over-Union between predicted and target masks."""
    p = pred_mask >= threshold
    t = target_mask >= threshold
    inter = int(np.logical_and(p, t).sum())
    union = int(np.logical_or(p, t).sum())
    if union == 0:
        return 1.0
    return float(inter / union)


def compute_dice(pred_mask: np.ndarray, target_mask: np.ndarray, threshold: float = 0.5) -> float:
    """Compute Dice score between predicted and target masks."""
    p = pred_mask >= threshold
    t = target_mask >= threshold
    denom = int(p.sum()) + int(t.sum())
    if denom == 0:
        return 1.0
    inter = int(np.logical_and(p, t).sum())
    return float((2.0 * inter) / denom)


def evaluate_line_mask_batch(
    pred_masks: np.ndarray,
    target_masks: np.ndarray,
    sample_ids: Sequence[str],
    threshold: float = 0.5,
    pass_iou: float = 0.7,
) -> List[Dict[str, Any]]:
    """Evaluate a batch of line mask predictions against ground-truth line masks."""
    records: List[Dict[str, Any]] = []
    for i, sid in enumerate(sample_ids):
        iou = compute_mask_iou(pred_masks[i], target_masks[i], threshold=threshold)
        dice = compute_dice(pred_masks[i], target_masks[i], threshold=threshold)
        records.append(
            {
                "sample_id": str(sid),
                "iou": round(iou, 4),
                "dice": round(dice, 4),
                "status": "PASSED" if iou >= pass_iou else "FAILED",
            }
        )
    return records


def summarize_line_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate line IoU, Dice, and pass rate."""
    if not records:
        return {"total": 0, "mean_iou": 0.0, "mean_dice": 0.0, "pass_rate": 0.0}
    passed = sum(1 for r in records if r["status"] == "PASSED")
    return {
        "total": len(records),
        "mean_iou": float(np.mean([r["iou"] for r in records])),
        "mean_dice": float(np.mean([r["dice"] for r in records])),
        "pass_rate": passed / len(records),
    }
