"""Explicit, inspectable PyTorch training loop with immutable experiment artifacts."""

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from src.data.dataset import GeoPointDataset, collate_geopoint_batch
from src.models.point_detector import PointDetector
from src.training.checkpoint import save_checkpoint
from src.training.losses import HeatmapMSELoss
from src.training.validation import validate_epoch
from src.utils.config import save_config
from src.utils.logging import get_logger
from src.utils.seed import set_global_seed


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically via temp file + replace so readers never see partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(path)


def _read_control_command(control_path: Path) -> Optional[str]:
    """Read optional control command ('pause', 'resume', 'stop', 'save_checkpoint')."""
    if not control_path.exists():
        return None
    try:
        with control_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("command")
    except (OSError, json.JSONDecodeError):
        return None


def _clear_control_command(control_path: Path) -> None:
    try:
        if control_path.exists():
            control_path.unlink()
    except OSError:
        pass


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
    in_channels = int(model_cfg.get("in_channels", ds_cfg.get("resolution", {}).get("channels", 1)))
    is_multi = str(ds_cfg.get("geometry", {}).get("type", "point")) == "point_collection"
    min_peak_dist = int(eval_cfg.get("min_peak_distance", 5))

    train_ds = GeoPointDataset(root_dir / "training", heatmap_sigma=sigma, in_channels=in_channels)
    val_ds = GeoPointDataset(root_dir / "validation", heatmap_sigma=sigma, in_channels=in_channels)

    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg.get("num_workers", 0))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_geopoint_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_geopoint_batch,
    )

    device = str(train_cfg.get("device", "cpu"))
    model = PointDetector(
        in_channels=in_channels,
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

    metrics_dir = exp_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "metrics.csv"
    status_path = exp_dir / "status.json"
    control_path = exp_dir / "control.json"
    best_val_err = float("inf")
    history: List[Dict[str, Any]] = []
    start_time = time.time()
    total_steps = epochs * max(1, len(train_loader))
    global_step = 0
    stop_requested = False
    last_train_loss: Optional[float] = None
    last_val_loss: Optional[float] = None

    def _emit_status(state: str, epoch_idx: int) -> None:
        elapsed = time.time() - start_time
        eta = (elapsed / global_step) * (total_steps - global_step) if global_step > 0 else None
        _write_json_atomic(
            status_path,
            {
                "status": state,
                "experiment_id": exp_cfg["id"],
                "stage": exp_cfg["stage"],
                "epoch": epoch_idx,
                "total_epochs": epochs,
                "step": global_step,
                "total_steps": total_steps,
                "elapsed_sec": round(elapsed, 2),
                "eta_sec": round(eta, 2) if eta is not None else None,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "train_loss": last_train_loss,
                "val_loss": last_val_loss,
                "best_val_score": None if best_val_err == float("inf") else round(best_val_err, 4),
                "device": device,
                "updated_at": time.time(),
            },
        )

    _emit_status("running", 0)

    with metrics_path.open("w", newline="", encoding="utf-8") as csv_file:
        fieldnames = [
            "epoch",
            "learning_rate",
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
                cmd = _read_control_command(control_path)
                if cmd == "pause":
                    _emit_status("paused", epoch)
                    while _read_control_command(control_path) == "pause":
                        time.sleep(0.5)
                    cmd = _read_control_command(control_path)
                    if cmd == "resume":
                        _clear_control_command(control_path)
                    _emit_status("running", epoch)
                if cmd == "save_checkpoint":
                    _clear_control_command(control_path)
                    save_checkpoint(
                        model,
                        optimizer,
                        epoch,
                        {"epoch": epoch, "step": global_step, "train_loss": last_train_loss},
                        exp_dir / "checkpoints" / "manual.pt",
                    )
                if cmd == "stop":
                    _clear_control_command(control_path)
                    stop_requested = True
                    break

                images = batch["image"].to(device)
                targets = batch["target_heatmap"].to(device)

                optimizer.zero_grad()
                preds = model(images)
                loss = criterion(preds, targets)
                loss.backward()
                optimizer.step()

                loss_val = float(loss.item())
                running_loss += loss_val
                batches += 1
                global_step += 1
                last_train_loss = round(loss_val, 6)

                if global_step % 10 == 0 or batches == len(train_loader):
                    _emit_status("running", epoch)

            if stop_requested:
                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    {"epoch": epoch, "step": global_step, "train_loss": last_train_loss},
                    exp_dir / "checkpoints" / "last_checkpoint.pt",
                )
                _emit_status("stopped", epoch)
                break

            train_loss = running_loss / max(1, batches)
            last_train_loss = round(train_loss, 6)
            val_out = validate_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                confidence_threshold=conf_thresh,
                tolerance_px=tol_px,
                multi_point=is_multi,
                min_peak_distance=min_peak_dist,
            )
            summary = val_out["summary"]
            last_val_loss = round(summary["val_loss"], 6)

            row = {
                "epoch": epoch,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "train_loss": last_train_loss,
                "val_loss": last_val_loss,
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

            save_checkpoint(model, optimizer, epoch, row, exp_dir / "checkpoints" / "last_checkpoint.pt")
            if summary["mean_localization_error_px"] < best_val_err:
                best_val_err = summary["mean_localization_error_px"]
                save_checkpoint(model, optimizer, epoch, row, exp_dir / "checkpoints" / "best_model.pt")
            save_every = int(train_cfg.get("save_every_epochs", 0))
            if save_every > 0 and epoch % save_every == 0:
                save_checkpoint(model, optimizer, epoch, row, exp_dir / "checkpoints" / f"epoch_{epoch:03d}.pt")

            _write_json_atomic(exp_dir / "val_predictions.json", {"epoch": epoch, "records": val_out["records"]})
            _emit_status("running", epoch)

    if not stop_requested:
        _emit_status("completed", epochs)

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
