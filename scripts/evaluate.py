"""CLI to evaluate PointDetector or MultiHeadGeoDetector checkpoints on validation/testing splits."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.v2_dataset import GeoV2Dataset, collate_geov2_batch
from src.evaluation.line_metrics import evaluate_line_mask_batch, summarize_line_metrics
from src.evaluation.metrics import (
    evaluate_multi_point_batch,
    evaluate_single_point_batch,
    summarize_multi_point_metrics,
    summarize_stage_01_metrics,
)
from src.evaluation.visualize import save_prediction_diagnostic
from src.inference.predictor import inspect_checkpoint_architecture
from src.models.multi_head_detector import MultiHeadGeoDetector
from src.models.point_detector import PointDetector
from src.training.train import normalize_training_config, resolve_device
from src.utils.config import load_config
from src.utils.logging import get_logger


def _build_eval_dataset(ds_cfg: Dict[str, Any], split_name: str, in_channels: int, sigma: float) -> Dataset:
    roots = ds_cfg.get("dataset_roots")
    if roots:
        parts = [
            GeoV2Dataset(Path(r) / split_name, in_channels=in_channels, point_sigma=sigma)
            for r in roots
            if (Path(r) / split_name / "manifest.json").exists()
        ]
        if not parts:
            raise FileNotFoundError(f"No valid '{split_name}' splits found in dataset_roots: {roots}")
        return ConcatDataset(parts) if len(parts) > 1 else parts[0]
    return GeoV2Dataset(Path(ds_cfg["root_dir"]) / split_name, in_channels=in_channels, point_sigma=sigma)


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoEvaluator — Point & Multi-Head Evaluation")
    parser.add_argument("--config", type=str, default="configs/v2/D02.yaml")
    parser.add_argument("--experiment", type=str, required=True, help="Path to experiment directory")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional explicit checkpoint path")
    parser.add_argument("--split", type=str, default="testing", choices=["validation", "testing"])
    args = parser.parse_args()

    logger = get_logger("GeoEvaluator")
    cfg = normalize_training_config(load_config(args.config))
    exp_dir = Path(args.experiment)

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpt_path = exp_dir / "checkpoints" / "best_model.pt"
        if not ckpt_path.exists():
            ckpt_path = exp_dir / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ds_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluation"]
    device = resolve_device(cfg["training"].get("device", "auto"))

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    arch = inspect_checkpoint_architecture(state)
    is_multi_head = bool(arch["is_multi_head"])
    in_channels = int(
        arch["in_channels"]
        if arch["in_channels"] is not None
        else model_cfg.get("in_channels", ds_cfg.get("resolution", {}).get("channels", 3))
    )
    base_channels = int(
        arch["base_channels"] if arch["base_channels"] is not None else model_cfg.get("base_channels", 16)
    )

    if is_multi_head:
        model: torch.nn.Module = MultiHeadGeoDetector(in_channels=in_channels, base_channels=base_channels)
    else:
        model = PointDetector(in_channels=in_channels, base_channels=base_channels)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    conf_thresh = float(eval_cfg.get("confidence_threshold", 0.35))
    tol_px = float(eval_cfg.get("tolerance_px", 2.0))
    min_peak_dist = int(eval_cfg.get("min_peak_distance", 5))
    sigma = float(model_cfg.get("heatmap_sigma", 2.5))

    dataset = _build_eval_dataset(ds_cfg, args.split, in_channels=in_channels, sigma=sigma)
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        collate_fn=collate_geov2_batch,
    )

    is_single_point_only = (
        not is_multi_head and str(ds_cfg.get("geometry", {}).get("type", "point")) == "point"
    )
    geom_cfg = cfg.get("geometry", {})
    supervise_points = bool(geom_cfg.get("points", {}).get("enabled", True))
    supervise_lines = bool(geom_cfg.get("lines", {}).get("enabled", is_multi_head))

    pt_records: List[Dict[str, Any]] = []
    ln_records: List[Dict[str, Any]] = []
    diag_dir = exp_dir / "predictions" / args.split
    max_diag = int(eval_cfg.get("max_visual_diagnostics", 12))
    max_fail = int(eval_cfg.get("max_failure_cases", 50))
    diag_saved = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            active_heads_batch = batch["active_heads"]
            sample_ids = batch["sample_id"]

            if is_multi_head:
                out = model(images)
                pt_hms = out["point_heatmap"].squeeze(1).cpu().numpy()
                ln_masks = out["line_mask"].squeeze(1).cpu().numpy()
                ep_hms = out["endpoint_heatmap"].squeeze(1).cpu().numpy()
            else:
                pt_hms = model(images).squeeze(1).cpu().numpy()
                ln_masks = None
                ep_hms = None

            gt_pts_list = [g.numpy() for g in batch["gt_points"]]
            gt_lines_list = [g.numpy() for g in batch["gt_lines"]]

            batch_pt_map: Dict[str, Dict[str, Any]] = {}
            pt_idxs = [
                i
                for i, ah in enumerate(active_heads_batch)
                if supervise_points and ("point" in ah or not is_multi_head)
            ]
            if pt_idxs:
                sub_hms = pt_hms[pt_idxs]
                sub_gt = [gt_pts_list[i] for i in pt_idxs]
                sub_sids = [sample_ids[i] for i in pt_idxs]
                if is_single_point_only and all(len(g) == 1 for g in sub_gt):
                    recs = evaluate_single_point_batch(
                        pred_heatmaps=sub_hms,
                        gt_points=np.stack(sub_gt, axis=0),
                        sample_ids=sub_sids,
                        confidence_threshold=conf_thresh,
                        tolerance_px=tol_px,
                    )
                else:
                    recs = evaluate_multi_point_batch(
                        pred_heatmaps=sub_hms,
                        gt_points_list=sub_gt,
                        sample_ids=sub_sids,
                        confidence_threshold=conf_thresh,
                        tolerance_px=tol_px,
                        min_peak_distance=min_peak_dist,
                    )
                pt_records.extend(recs)
                for r in recs:
                    batch_pt_map[r["sample_id"]] = r

            batch_ln_map: Dict[str, Dict[str, Any]] = {}
            if is_multi_head and supervise_lines and ln_masks is not None and ep_hms is not None:
                ln_idxs = [i for i, ah in enumerate(active_heads_batch) if "line" in ah]
                if ln_idxs:
                    gt_ln_masks = batch["line_mask"].squeeze(1).numpy()[ln_idxs]
                    recs_ln = evaluate_line_mask_batch(
                        pred_masks=ln_masks[ln_idxs],
                        target_masks=gt_ln_masks,
                        sample_ids=[sample_ids[i] for i in ln_idxs],
                        pred_endpoints=ep_hms[ln_idxs],
                        gt_lines_list=[gt_lines_list[i] for i in ln_idxs],
                        endpoint_threshold=conf_thresh,
                        min_peak_distance=min_peak_dist,
                    )
                    ln_records.extend(recs_ln)
                    for r in recs_ln:
                        batch_ln_map[r["sample_id"]] = r

            for i, sid in enumerate(sample_ids):
                rec: Dict[str, Any] = {}
                if sid in batch_pt_map:
                    rec.update(batch_pt_map[sid])
                if sid in batch_ln_map:
                    ln_r = batch_ln_map[sid]
                    pt_ok = rec.get("status", "PASSED") == "PASSED"
                    ln_ok = ln_r["status"] == "PASSED"
                    rec.update(ln_r)
                    rec["status"] = "PASSED" if (pt_ok and ln_ok) else "FAILED"
                if not rec:
                    continue

                if diag_saved < max_diag or (rec["status"] == "FAILED" and diag_saved < max_diag + max_fail):
                    img_t = images[i].cpu().numpy()
                    if img_t.shape[0] == 3:
                        raw_img = np.clip((1.0 - np.transpose(img_t, (1, 2, 0))) * 255.0, 0, 255).astype(np.uint8)
                    else:
                        raw_img = np.clip((1.0 - img_t[0]) * 255.0, 0, 255).astype(np.uint8)
                    save_prediction_diagnostic(
                        image=raw_img,
                        heatmap=pt_hms[i],
                        record=rec,
                        output_path=diag_dir / f"{sid}.png",
                        line_mask=ln_masks[i] if ln_masks is not None else None,
                        gt_lines=gt_lines_list[i] if len(gt_lines_list[i]) > 0 else None,
                        endpoint_heatmap=ep_hms[i] if ep_hms is not None else None,
                    )
                    diag_saved += 1

    pt_summary = (
        (summarize_stage_01_metrics(pt_records) if is_single_point_only else summarize_multi_point_metrics(pt_records))
        if pt_records
        else None
    )
    ln_summary = summarize_line_metrics(ln_records) if ln_records else None

    summary: Dict[str, Any] = {"architecture": "multi_head" if is_multi_head else "point_only"}
    if pt_summary is not None:
        summary["points"] = pt_summary
        summary["pass_rate"] = pt_summary["pass_rate"]
        summary["mean_localization_error_px"] = pt_summary["mean_localization_error_px"]
        summary["precision"] = pt_summary["precision"]
        summary["recall"] = pt_summary["recall"]
    if ln_summary is not None:
        summary["lines"] = ln_summary
        if pt_summary is not None:
            summary["pass_rate"] = 0.5 * (pt_summary["pass_rate"] + ln_summary["pass_rate"])
        else:
            summary["pass_rate"] = ln_summary["pass_rate"]
            summary["mean_localization_error_px"] = ln_summary.get("mean_ep_err_px", 0.0)
            summary["precision"] = ln_summary["mean_iou"]
            summary["recall"] = ln_summary["mean_dice"]

    failures = [r for r in pt_records if r["status"] == "FAILED"] + [r for r in ln_records if r["status"] == "FAILED"]
    eval_out = {"split": args.split, "checkpoint": str(ckpt_path), "summary": summary, "failures": failures[:max_fail]}
    out_path = exp_dir / f"eval_{args.split}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)

    logger.info("Evaluation (%s, %s) saved to %s", args.split, summary["architecture"], out_path)
    if pt_summary is not None:
        logger.info(
            "  Points: pass_rate=%.4f mean_err=%.4fpx precision=%.4f recall=%.4f",
            pt_summary["pass_rate"],
            pt_summary["mean_localization_error_px"],
            pt_summary["precision"],
            pt_summary["recall"],
        )
    if ln_summary is not None:
        logger.info(
            "  Lines:  pass_rate=%.4f mean_iou=%.4f mean_dice=%.4f ep_err=%.3fpx",
            ln_summary["pass_rate"],
            ln_summary["mean_iou"],
            ln_summary["mean_dice"],
            ln_summary.get("mean_ep_err_px", -1.0),
        )


if __name__ == "__main__":
    main()
