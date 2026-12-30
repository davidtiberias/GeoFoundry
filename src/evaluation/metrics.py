"""Objective Stage 01 point detection metrics and failure categorization."""

from typing import Any, Dict, List, Sequence

import numpy as np

from src.geometry.point import (
    Point2D,
    euclidean_distance,
    extract_multi_peaks,
    extract_peak_coordinate,
    match_points_one_to_one,
)


def evaluate_single_point_batch(
    pred_heatmaps: np.ndarray,
    gt_points: np.ndarray,
    sample_ids: Sequence[str],
    confidence_threshold: float = 0.3,
    tolerance_px: float = 2.0,
) -> List[Dict[str, Any]]:
    """Evaluate a batch of Stage 01 predictions against ground truth."""
    records: List[Dict[str, Any]] = []

    for i, sample_id in enumerate(sample_ids):
        heatmap = pred_heatmaps[i]
        pred_x, pred_y, conf = extract_peak_coordinate(heatmap)
        if len(gt_points[i]) == 0:
            detected = conf >= confidence_threshold
            records.append(
                {
                    "sample_id": str(sample_id),
                    "status": "FAILED" if detected else "PASSED",
                    "failure_category": "false_positive" if detected else None,
                    "ground_truth": [],
                    "prediction": [round(pred_x, 3), round(pred_y, 3)] if detected else [],
                    "localization_error": 0.0,
                    "confidence": round(conf, 4),
                    "detected": detected,
                }
            )
            continue
        gt_x, gt_y = float(gt_points[i][0][0]), float(gt_points[i][0][1])

        gt_pt = Point2D(x=gt_x, y=gt_y, id=0)
        pred_pt = Point2D(x=pred_x, y=pred_y, id=0)
        loc_error = euclidean_distance(gt_pt, pred_pt)

        detected = conf >= confidence_threshold
        if not detected:
            status = "FAILED"
            failure_category = "missed_detection"
        elif loc_error > tolerance_px:
            status = "FAILED"
            failure_category = "wrong_position"
        else:
            status = "PASSED"
            failure_category = None

        records.append(
            {
                "sample_id": str(sample_id),
                "status": status,
                "failure_category": failure_category,
                "ground_truth": [round(gt_x, 3), round(gt_y, 3)],
                "prediction": [round(pred_x, 3), round(pred_y, 3)],
                "localization_error": round(loc_error, 4),
                "confidence": round(conf, 4),
                "detected": detected,
            }
        )

    return records


def summarize_stage_01_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate precision, recall, localization error, and pass rate."""
    if not records:
        return {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "pass_rate": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "mean_localization_error_px": 0.0,
            "max_localization_error_px": 0.0,
        }

    total = len(records)
    passed = sum(1 for r in records if r["status"] == "PASSED")
    detected_count = sum(1 for r in records if r["detected"])

    # In Stage 01 (1 GT point per image, at most 1 peak extracted):
    # TP = passed (detected and within tolerance)
    # FP = detected but outside tolerance
    # FN = not detected (or missed within tolerance)
    tp = passed
    precision = tp / detected_count if detected_count > 0 else 0.0
    recall = tp / total

    errors = [r["localization_error"] for r in records]
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": passed / total,
        "precision": precision,
        "recall": recall,
        "mean_localization_error_px": float(np.mean(errors)),
        "max_localization_error_px": float(np.max(errors)),
    }


def evaluate_multi_point_batch(
    pred_heatmaps: np.ndarray,
    gt_points_list: Sequence[np.ndarray],
    sample_ids: Sequence[str],
    confidence_threshold: float = 0.3,
    tolerance_px: float = 2.0,
    min_peak_distance: int = 5,
) -> List[Dict[str, Any]]:
    """Evaluate variable-count point predictions using greedy 1-to-1 matching."""
    records: List[Dict[str, Any]] = []

    for i, sample_id in enumerate(sample_ids):
        heatmap = pred_heatmaps[i]
        peaks = extract_multi_peaks(
            heatmap,
            threshold=confidence_threshold,
            min_distance=min_peak_distance,
        )
        gt_arr = gt_points_list[i]
        gt_pts = [Point2D(x=float(pt[0]), y=float(pt[1]), id=idx) for idx, pt in enumerate(gt_arr)]
        pred_pts = [Point2D(x=px, y=py, id=idx) for idx, (px, py, _c) in enumerate(peaks)]

        matches, unmatched_gt, unmatched_pred = match_points_one_to_one(
            gt_pts, pred_pts, tolerance_px=tolerance_px
        )
        tp = len(matches)
        fp = len(unmatched_pred)
        fn = len(unmatched_gt)
        exact_count = len(pred_pts) == len(gt_pts)
        mean_err = float(np.mean([m[2] for m in matches])) if matches else float("nan")
        mean_conf = float(np.mean([p[2] for p in peaks])) if peaks else 0.0

        if fn == 0 and fp == 0:
            status = "PASSED"
            failure_category = None
        elif fn > 0 and fp == 0:
            status = "FAILED"
            failure_category = "missed_detection"
        elif fp > 0 and fn == 0:
            status = "FAILED"
            failure_category = "false_positive"
        else:
            status = "FAILED"
            failure_category = "wrong_position_or_count"

        records.append(
            {
                "sample_id": str(sample_id),
                "status": status,
                "failure_category": failure_category,
                "gt_count": len(gt_pts),
                "pred_count": len(pred_pts),
                "exact_count": exact_count,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "ground_truth": [[round(p.x, 3), round(p.y, 3)] for p in gt_pts],
                "prediction": [[round(p.x, 3), round(p.y, 3)] for p in pred_pts],
                "localization_error": round(mean_err, 4) if not np.isnan(mean_err) else None,
                "confidence": round(mean_conf, 4),
            }
        )

    return records


def summarize_multi_point_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate precision, recall, count accuracy, and localization error across samples."""
    if not records:
        return {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "pass_rate": 0.0,
            "count_accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "mean_localization_error_px": 0.0,
            "max_localization_error_px": 0.0,
        }

    total = len(records)
    passed = sum(1 for r in records if r["status"] == "PASSED")
    exact_counts = sum(1 for r in records if r.get("exact_count", False))
    total_tp = sum(r.get("tp", 0) for r in records)
    total_fp = sum(r.get("fp", 0) for r in records)
    total_fn = sum(r.get("fn", 0) for r in records)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0

    valid_errors = [r["localization_error"] for r in records if r["localization_error"] is not None]
    has_gt = (total_tp + total_fn) > 0
    default_err = 999.0 if has_gt else 0.0
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": passed / total,
        "count_accuracy": exact_counts / total,
        "precision": precision,
        "recall": recall,
        "mean_localization_error_px": float(np.mean(valid_errors)) if valid_errors else default_err,
        "max_localization_error_px": float(np.max(valid_errors)) if valid_errors else default_err,
    }
