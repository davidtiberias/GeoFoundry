"""Objective line detection metrics (IoU, Dice, and endpoint matching)."""

from typing import Any, Dict, List, Sequence

import numpy as np

from src.geometry.point import Point2D, extract_multi_peaks, match_points_one_to_one


def compute_mask_iou(pred_mask: np.ndarray, target_mask: np.ndarray, threshold: float = 0.5) -> float:
    """Compute binary Intersection-over-Union between predicted and target masks."""
    if pred_mask.shape != target_mask.shape:
        raise ValueError(f"Mask shape mismatch: {pred_mask.shape} vs {target_mask.shape}")
    p = pred_mask >= threshold
    t = target_mask >= threshold
    inter = int(np.logical_and(p, t).sum())
    union = int(np.logical_or(p, t).sum())
    if union == 0:
        return 1.0
    return float(inter / union)


def compute_dice(pred_mask: np.ndarray, target_mask: np.ndarray, threshold: float = 0.5) -> float:
    """Compute Dice score between predicted and target masks."""
    if pred_mask.shape != target_mask.shape:
        raise ValueError(f"Mask shape mismatch: {pred_mask.shape} vs {target_mask.shape}")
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
    pred_endpoints: Sequence[np.ndarray] = None,
    gt_lines_list: Sequence[np.ndarray] = None,
    endpoint_threshold: float = 0.35,
    endpoint_tolerance_px: float = 3.0,
    min_peak_distance: int = 5,
) -> List[Dict[str, Any]]:
    """Evaluate line mask predictions (and optionally endpoint heatmaps) against ground truth."""
    records: List[Dict[str, Any]] = []
    for i, sid in enumerate(sample_ids):
        iou = compute_mask_iou(pred_masks[i], target_masks[i], threshold=threshold)
        dice = compute_dice(pred_masks[i], target_masks[i], threshold=threshold)
        rec: Dict[str, Any] = {
            "sample_id": str(sid),
            "iou": round(iou, 4),
            "dice": round(dice, 4),
            "status": "PASSED" if iou >= pass_iou else "FAILED",
        }
        if pred_endpoints is not None and gt_lines_list is not None:
            gt_lines = gt_lines_list[i]
            gt_eps: List[Point2D] = []
            for seg in gt_lines:
                gt_eps.append(Point2D(x=float(seg[0]), y=float(seg[1]), id=len(gt_eps)))
                gt_eps.append(Point2D(x=float(seg[2]), y=float(seg[3]), id=len(gt_eps)))
            peaks = extract_multi_peaks(
                pred_endpoints[i],
                threshold=endpoint_threshold,
                min_distance=min_peak_distance,
                max_peaks=80,
            )
            pred_eps = [Point2D(x=px, y=py, id=idx) for idx, (px, py, _c) in enumerate(peaks)]
            matches, unmatched_gt, unmatched_pred = match_points_one_to_one(
                gt_eps, pred_eps, tolerance_px=endpoint_tolerance_px
            )
            tp = len(matches)
            fp = len(unmatched_pred)
            fn = len(unmatched_gt)
            rec["ep_precision"] = round(tp / (tp + fp), 4) if (tp + fp) > 0 else (1.0 if not gt_eps else 0.0)
            rec["ep_recall"] = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 1.0
            rec["ep_mean_err_px"] = round(float(np.mean([m[2] for m in matches])), 4) if matches else None
            rec["ep_gt_count"] = len(gt_eps)
            rec["ep_pred_count"] = len(pred_eps)
        records.append(rec)
    return records


def summarize_line_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate line IoU, Dice, optional endpoint metrics, and pass rate."""
    if not records:
        return {"total": 0, "mean_iou": 0.0, "mean_dice": 0.0, "pass_rate": 0.0}
    passed = sum(1 for r in records if r["status"] == "PASSED")
    out: Dict[str, float] = {
        "total": len(records),
        "mean_iou": float(np.mean([r["iou"] for r in records])),
        "mean_dice": float(np.mean([r["dice"] for r in records])),
        "pass_rate": passed / len(records),
    }
    if any("ep_precision" in r for r in records):
        out["mean_ep_precision"] = float(np.mean([r["ep_precision"] for r in records if "ep_precision" in r]))
        out["mean_ep_recall"] = float(np.mean([r["ep_recall"] for r in records if "ep_recall" in r]))
        errs = [r["ep_mean_err_px"] for r in records if r.get("ep_mean_err_px") is not None]
        if errs:
            out["mean_ep_err_px"] = float(np.mean(errs))
    return out
