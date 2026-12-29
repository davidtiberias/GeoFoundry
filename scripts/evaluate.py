"""CLI to evaluate a trained Stage 01 checkpoint on the unseen testing split."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import GeoPointDataset, collate_geopoint_batch
from src.evaluation.metrics import (
    evaluate_multi_point_batch,
    evaluate_single_point_batch,
    summarize_multi_point_metrics,
    summarize_stage_01_metrics,
)
from src.evaluation.visualize import save_prediction_diagnostic
from src.models.point_detector import PointDetector
from src.training.checkpoint import load_checkpoint
from src.training.train import normalize_training_config
from src.utils.config import load_config
from src.utils.logging import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoEvaluator — Stage 01 Evaluation")
    parser.add_argument("--config", type=str, default="configs/v2/D02.yaml")
    parser.add_argument("--experiment", type=str, required=True, help="Path to experiment directory")
    parser.add_argument("--split", type=str, default="testing", choices=["validation", "testing"])
    args = parser.parse_args()

    logger = get_logger("GeoEvaluator")
    cfg = normalize_training_config(load_config(args.config))
    exp_dir = Path(args.experiment)
    ckpt_path = exp_dir / "checkpoints" / "best_model.pt"
    if not ckpt_path.exists():
        ckpt_path = exp_dir / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found in {exp_dir / 'checkpoints'}")

    ds_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluation"]
    device = str(cfg["training"].get("device", "cpu"))

    in_channels = int(model_cfg.get("in_channels", ds_cfg.get("resolution", {}).get("channels", 1)))
    is_multi = str(ds_cfg.get("geometry", {}).get("type", "point")) == "point_collection"
    min_peak_dist = int(eval_cfg.get("min_peak_distance", 5))

    split_dir = Path(ds_cfg["root_dir"]) / args.split
    dataset = GeoPointDataset(
        split_dir,
        heatmap_sigma=float(model_cfg.get("heatmap_sigma", 2.5)),
        in_channels=in_channels,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        collate_fn=collate_geopoint_batch,
    )

    model = PointDetector(
        in_channels=in_channels,
        base_channels=int(model_cfg.get("base_channels", 16)),
    )
    load_checkpoint(ckpt_path, model, device=device)

    all_records = []
    diag_dir = exp_dir / "predictions" / args.split
    max_diag = int(eval_cfg.get("max_visual_diagnostics", 12))
    diag_saved = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            heatmaps = model(images).squeeze(1).cpu().numpy()
            gt_raw = batch["gt_points"]
            gt_points = [g.numpy() for g in gt_raw] if isinstance(gt_raw, list) else gt_raw.numpy()
            if is_multi:
                records = evaluate_multi_point_batch(
                    pred_heatmaps=heatmaps,
                    gt_points_list=gt_points,
                    sample_ids=batch["sample_id"],
                    confidence_threshold=float(eval_cfg.get("confidence_threshold", 0.3)),
                    tolerance_px=float(eval_cfg.get("tolerance_px", 2.0)),
                    min_peak_distance=min_peak_dist,
                )
            else:
                records = evaluate_single_point_batch(
                    pred_heatmaps=heatmaps,
                    gt_points=gt_points,
                    sample_ids=batch["sample_id"],
                    confidence_threshold=float(eval_cfg.get("confidence_threshold", 0.3)),
                    tolerance_px=float(eval_cfg.get("tolerance_px", 2.0)),
                )
            all_records.extend(records)

            for i, rec in enumerate(records):
                if diag_saved < max_diag or rec["status"] == "FAILED":
                    if diag_saved < max_diag + int(eval_cfg.get("max_failure_cases", 50)):
                        raw_img = (1.0 - images[i, 0].cpu().numpy()) * 255.0
                        save_prediction_diagnostic(
                            image=raw_img.astype(np.uint8),
                            heatmap=heatmaps[i],
                            record=rec,
                            output_path=diag_dir / f"{rec['sample_id']}.png",
                        )
                        diag_saved += 1

    summary = summarize_multi_point_metrics(all_records) if is_multi else summarize_stage_01_metrics(all_records)
    failures = [r for r in all_records if r["status"] == "FAILED"]

    eval_out = {"split": args.split, "summary": summary, "failures": failures[: int(eval_cfg.get("max_failure_cases", 50))]}
    out_path = exp_dir / f"eval_{args.split}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)

    logger.info(
        "Evaluation (%s): pass_rate=%.4f mean_err=%.4fpx precision=%.4f recall=%.4f",
        args.split,
        summary["pass_rate"],
        summary["mean_localization_error_px"],
        summary["precision"],
        summary["recall"],
    )


if __name__ == "__main__":
    main()
