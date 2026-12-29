"""Explicit, inspectable PyTorch training loop with immutable experiment artifacts."""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

from src.data.dataset import GeoPointDataset
from src.models.point_detector import PointDetector
from src.training.checkpoint import save_checkpoint
from src.training.losses import HeatmapMSELoss
from src.training.validation import validate_epoch
from src.utils.config import save_config
from src.utils.logging import get_logger
from src.utils.seed import set_global_seed


def train_stage_01(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a complete Stage 01 training experiment and preserve all artifacts."""
    exp_cfg = config["experiment"]
    ds_cfg = config["dataset"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]

    exp_dir = Path(exp_cfg["output_dir"])
    exp_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("GeoTrainer", log_file=exp_dir / "train.log")

    seed = int(exp_cfg["seed"])
    set_global_seed(seed, deterministic=bool(train_cfg.get("deterministic", True)))
    save_config(config, exp_dir / "config.yaml")

    root_dir = Path(ds_cfg["root_dir"])
    sigma = float(model_cfg.get("heatmap_sigma", 2.5))

    train_ds = GeoPointDataset(root_dir / "training", heatmap_sigma=sigma)
    val_ds = GeoPointDataset(root_dir / "validation", heatmap_sigma=sigma)

    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    device = str(train_cfg.get("device", "cpu"))
    model = PointDetector(
        in_channels=int(model_cfg.get("in_channels", 1)),
        base_channels=int(model_cfg.get("base_channels", 16)),
    ).to(device)

    criterion = HeatmapMSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )

    epochs = int(train_cfg["epochs"])
    conf_thresh = float(eval_cfg.get("confidence_threshold", 0.3))
    tol_px = float(eval_cfg.get("tolerance_px", 2.0))

    metrics_path = exp_dir / "metrics.csv"
    best_val_err = float("inf")
    history: List[Dict[str, Any]] = []

    with metrics_path.open("w", newline="", encoding="utf-8") as csv_file:
        fieldnames = [
            "epoch",
            "train_loss",
            "val_loss",
            "mean_localization_error_px",
            "precision",
            "recall",
            "pass_rate",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            batches = 0

            for batch in train_loader:
                images = batch["image"].to(device)
                targets = batch["target_heatmap"].to(device)

                optimizer.zero_grad()
                preds = model(images)
                loss = criterion(preds, targets)
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item())
                batches += 1

            train_loss = running_loss / max(1, batches)
            val_out = validate_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                confidence_threshold=conf_thresh,
                tolerance_px=tol_px,
            )
            summary = val_out["summary"]

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(summary["val_loss"], 6),
                "mean_localization_error_px": round(summary["mean_localization_error_px"], 4),
                "precision": round(summary["precision"], 4),
                "recall": round(summary["recall"], 4),
                "pass_rate": round(summary["pass_rate"], 4),
            }
            writer.writerow(row)
            csv_file.flush()
            history.append(row)

            logger.info(
                "Epoch %d/%d | train_loss=%.6f val_loss=%.6f loc_err=%.3fpx pass_rate=%.3f",
                epoch,
                epochs,
                row["train_loss"],
                row["val_loss"],
                row["mean_localization_error_px"],
                row["pass_rate"],
            )

            save_checkpoint(model, optimizer, epoch, row, exp_dir / "checkpoints" / "last.pt")
            if summary["mean_localization_error_px"] < best_val_err:
                best_val_err = summary["mean_localization_error_px"]
                save_checkpoint(model, optimizer, epoch, row, exp_dir / "checkpoints" / "best.pt")

    report = {
        "experiment_id": exp_cfg["id"],
        "stage": exp_cfg["stage"],
        "hypothesis": exp_cfg.get("hypothesis", ""),
        "best_val_localization_error_px": best_val_err,
        "final_epoch": history[-1] if history else {},
    }
    with (exp_dir / "report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    for handler in list(logger.handlers):
        if hasattr(handler, "close"):
            handler.close()
        logger.removeHandler(handler)

    return report
