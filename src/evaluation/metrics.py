"""Objective Stage 01 point detection metrics and failure categorization."""

from typing import Any, Dict, List, Sequence

import numpy as np

from src.geometry.point import Point2D, euclidean_distance, extract_peak_coordinate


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
