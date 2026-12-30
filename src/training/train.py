"""Explicit, inspectable PyTorch training loop with top-K checkpoints and interrupt/resume."""

import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from src.data.dataset import GeoPointDataset, collate_geopoint_batch
from src.data.packed_dataset import PACKED_FILENAME, PackedGeoV2Dataset
from src.models.point_detector import PointDetector
from src.training.checkpoint import (
    load_training_checkpoint,
    save_checkpoint,
    update_top_k_checkpoints,
)
from src.training.losses import HeatmapMSELoss
from src.training.validation import validate_epoch
from src.utils.config import save_config
from src.utils.logging import get_logger
from src.utils.seed import set_global_seed


def _write_json_atomic(path: Path, payload: Dict[str, Any], retries: int = 10) -> None:
    """Write JSON atomically with retry/backoff to survive transient Windows reader locks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    for attempt in range(retries):
        try:
            tmp_path.replace(path)
            return
        except PermissionError:
            if attempt == retries - 1:
                # Never crash a training run because the GUI briefly locked status.json
                try:
                    with path.open("w", encoding="utf-8") as f:
                        json.dump(payload, f, indent=2)
                    if tmp_path.exists():
                        tmp_path.unlink()
                except OSError:
                    pass
                return
            time.sleep(0.03 * (attempt + 1))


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


def _load_existing_metrics(metrics_path: Path) -> List[Dict[str, Any]]:
    if not metrics_path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    try:
        with metrics_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append(row)
    except OSError:
        return []
    return rows


def normalize_training_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize either a v1 config or a v2 dataset config (D01-D08) for training/monitoring."""
    if "collection" not in config:
        return config

    col = config["collection"]
    cfg_id = str(col["config_id"])
    res = config.get("resolution", {})
    channels = int(res.get("channels", 3))
    geom = config.get("geometry", {})
    pts_cfg = geom.get("points", {})
    pts_enabled = bool(pts_cfg.get("enabled", False))
    count_cfg = pts_cfg.get("count", {"min": 1, "max": 1})
    max_pts = int(count_cfg["max"]) if isinstance(count_cfg, dict) else int(count_cfg)

    lines_cfg = geom.get("lines", {})
    lines_enabled = bool(lines_cfg.get("enabled", False))
    l_count_cfg = lines_cfg.get("count", {"min": 1, "max": 1})
    max_lines = int(l_count_cfg["max"]) if isinstance(l_count_cfg, dict) else int(l_count_cfg)

    if pts_enabled and lines_enabled:
        geom_type = "mixed_primitives"
    elif lines_enabled:
        geom_type = "line_collection" if max_lines > 1 else "line"
    elif pts_enabled:
        geom_type = "point_collection" if max_pts > 1 else "point"
    else:
        geom_type = "point"
    seed_base = int(config.get("splits", {}).get("training", {}).get("seed_base", 12345))

    return {
        **config,
        "experiment": config.get(
            "experiment",
            {
                "id": f"{cfg_id.lower()}_experiment_001",
                "stage": col.get("milestone", "M01"),
                "name": f"v2_{cfg_id.lower()}",
                "hypothesis": f"Train GeoMind on v2 dataset {cfg_id}.",
                "seed": seed_base,
                "output_dir": f"experiments/v2/{cfg_id}/experiment_001",
            },
        ),
        "dataset": config.get(
            "dataset",
            {
                "name": f"{col['name']}_{cfg_id}",
                "stage": col.get("milestone", "M01"),
                "root_dir": f"{col['root_dir']}/{cfg_id}",
                "resolution": res,
                "geometry": {"type": geom_type},
            },
        ),
        "model": config.get(
            "model",
            {
                "name": f"geomind_{cfg_id.lower()}_001",
                "in_channels": channels,
                "base_channels": 16,
                "heatmap_sigma": 2.5,
            },
        ),
        "training": config.get(
            "training",
            {
                "device": "auto",
                "epochs": 20,
                "batch_size": 32,
                "learning_rate": 0.001,
                "weight_decay": 0.0001,
                "keep_best_k": 3,
                "num_workers": 0,
                "deterministic": True,
            },
        ),
        "evaluation": config.get(
            "evaluation",
            {
                "confidence_threshold": 0.35 if geom_type == "point_collection" else 0.3,
                "tolerance_px": 2.0,
                "min_peak_distance": 5,
                "max_failure_cases": 50,
                "max_visual_diagnostics": 12,
            },
        ),
    }


def resolve_device(requested: str = "auto") -> str:
    """Resolve 'auto'/'cuda'/'cpu' into an available PyTorch device string."""
    req = str(requested).lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return req


def _load_point_weights_flexible(
    model: PointDetector,
    ckpt_path: Path,
    device: str,
) -> Dict[str, Any]:
    """Load compatible weights from either PointDetector or MultiHeadGeoDetector."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src_state = ckpt.get("model_state_dict", ckpt)
    dst_state = model.state_dict()
    loaded = {}

    for k, v in src_state.items():
        if k in dst_state and dst_state[k].shape == v.shape:
            loaded[k] = v
        elif k.startswith("point_head."):
            mapped = "head." + k[len("point_head."):]
            if mapped in dst_state and dst_state[mapped].shape == v.shape:
                loaded[mapped] = v

    if not loaded:
        raise RuntimeError(f"No compatible tensors found in {ckpt_path} for PointDetector")

    dst_state.update(loaded)
    model.load_state_dict(dst_state)
    return {
        "source_epoch": ckpt.get("epoch", "?"),
        "loaded_tensors": len(loaded),
        "total_tensors": len(dst_state),
        "from_multi_head": any(k.startswith("line_head.") for k in src_state.keys()),
    }


def train_stage_01(
    config: Dict[str, Any],
    resume_from: Optional[Path] = None,
    init_from: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute or resume a Stage 01 / 01B / v2 point training experiment with top-K checkpoints."""
    config = normalize_training_config(config)
    exp_cfg = config["experiment"]
    ds_cfg = config["dataset"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]

    exp_dir = Path(exp_cfg["output_dir"])
    ckpt_dir = exp_dir / "checkpoints"
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("GeoTrainer", log_file=exp_dir / "train.log")

    seed = int(exp_cfg["seed"])
    set_global_seed(seed, deterministic=bool(train_cfg.get("deterministic", True)))
    save_config(config, exp_dir / "config.yaml")

    root_dir = Path(ds_cfg["root_dir"])
    sigma = float(model_cfg.get("heatmap_sigma", 2.5))
    in_channels = int(model_cfg.get("in_channels", ds_cfg.get("resolution", {}).get("channels", 1)))
    is_multi = str(ds_cfg.get("geometry", {}).get("type", "point")) == "point_collection"
    min_peak_dist = int(eval_cfg.get("min_peak_distance", 5))

    use_packed = bool(train_cfg.get("use_packed", True))
    randomize_feed = bool(train_cfg.get("randomize_feed", False))

    train_packed = root_dir / "training" / PACKED_FILENAME
    val_packed = root_dir / "validation" / PACKED_FILENAME
    if use_packed and train_packed.exists():
        train_ds = PackedGeoV2Dataset(
            train_packed, in_channels=in_channels, point_sigma=sigma, randomize_feed=randomize_feed
        )
    else:
        train_ds = GeoPointDataset(root_dir / "training", heatmap_sigma=sigma, in_channels=in_channels)
    if use_packed and val_packed.exists():
        val_ds = PackedGeoV2Dataset(
            val_packed, in_channels=in_channels, point_sigma=sigma, randomize_feed=False
        )
    else:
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

    device = resolve_device(train_cfg.get("device", "auto"))
    model = PointDetector(
        in_channels=in_channels,
        base_channels=int(model_cfg.get("base_channels", 16)),
    ).to(device)
    logger.info(
        "Using device: %s | packed=%s randomize=%s",
        device,
        isinstance(train_ds, PackedGeoV2Dataset),
        randomize_feed,
    )

    criterion = HeatmapMSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )

    epochs = int(train_cfg["epochs"])
    keep_best_k = max(1, int(train_cfg.get("keep_best_k", 3)))
    conf_thresh = float(eval_cfg.get("confidence_threshold", 0.3))
    tol_px = float(eval_cfg.get("tolerance_px", 2.0))

    metrics_dir = exp_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "metrics.csv"
    status_path = exp_dir / "status.json"
    control_path = exp_dir / "control.json"

    start_epoch = 1
    last_completed_epoch = 0
    best_val_err = float("inf")
    global_step = 0
    prev_elapsed_sec = 0.0
    history: List[Dict[str, Any]] = []
    resumed = False

    if init_from is not None and resume_from is None:
        init_path = Path(init_from)
        if init_path.exists():
            info = _load_point_weights_flexible(model, init_path, device=device)
            src_note = " (mapped point_head->head, skipped line_head)" if info["from_multi_head"] else ""
            logger.info(
                "Initialized %d/%d tensors from %s (source epoch %s)%s; starting fresh optimizer at epoch 1.",
                info["loaded_tensors"],
                info["total_tensors"],
                init_path,
                info["source_epoch"],
                src_note,
            )
        else:
            logger.warning("Init checkpoint %s not found; training from scratch.", init_path)

    if resume_from is not None:
        resume_path = Path(resume_from)
        if resume_path.exists():
            ckpt = load_training_checkpoint(resume_path, model=model, optimizer=optimizer, device=device)
            last_completed_epoch = int(ckpt.get("epoch", 0))
            start_epoch = last_completed_epoch + 1
            global_step = int(ckpt.get("global_step", last_completed_epoch * max(1, len(train_loader))))
            best_val_err = float(ckpt.get("best_val_err", float("inf")))
            prev_elapsed_sec = float(ckpt.get("elapsed_sec", 0.0))
            history = _load_existing_metrics(metrics_path)
            resumed = True
            logger.info(
                "Resumed from %s at epoch %d/%d (step=%d, best_val_err=%.4fpx)",
                resume_path,
                start_epoch,
                epochs,
                global_step,
                best_val_err if best_val_err < float("inf") else -1.0,
            )
        else:
            logger.warning("Resume checkpoint %s not found; starting fresh.", resume_path)

    start_time = time.time()
    total_steps = epochs * max(1, len(train_loader))
    stop_requested = False
    last_train_loss: Optional[float] = None
    last_val_loss: Optional[float] = None

    def _elapsed() -> float:
        return prev_elapsed_sec + (time.time() - start_time)

    def _emit_status(state: str, epoch_idx: int) -> None:
        elapsed = _elapsed()
        remaining = max(0, total_steps - global_step)
        eta = (elapsed / global_step) * remaining if global_step > 0 else None
        _write_json_atomic(
            status_path,
            {
                "status": state,
                "pid": os.getpid(),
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
                "keep_best_k": keep_best_k,
                "device": device,
                "updated_at": time.time(),
            },
        )

    def _save_last(epoch_completed: int, metrics_payload: Dict[str, Any]) -> None:
        save_checkpoint(
            model,
            optimizer,
            epoch_completed,
            metrics_payload,
            ckpt_dir / "last_checkpoint.pt",
            extra={
                "global_step": global_step,
                "best_val_err": best_val_err,
                "elapsed_sec": _elapsed(),
            },
        )

    _emit_status("running", last_completed_epoch)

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
    append_mode = resumed and metrics_path.exists() and metrics_path.stat().st_size > 0
    file_mode = "a" if append_mode else "w"

    try:
        with metrics_path.open(file_mode, newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if not append_mode:
                writer.writeheader()

            for epoch in range(start_epoch, epochs + 1):
                model.train()
                running_loss = 0.0
                batches = 0

                for batch in train_loader:
                    cmd = _read_control_command(control_path)
                    if cmd == "pause":
                        _emit_status("paused", last_completed_epoch)
                        while _read_control_command(control_path) == "pause":
                            time.sleep(0.5)
                        cmd = _read_control_command(control_path)
                        if cmd == "resume":
                            _clear_control_command(control_path)
                        _emit_status("running", epoch)
                    if cmd == "save_checkpoint":
                        _clear_control_command(control_path)
                        _save_last(
                            last_completed_epoch,
                            {"epoch": last_completed_epoch, "step": global_step, "train_loss": last_train_loss},
                        )
                    if cmd == "stop":
                        _clear_control_command(control_path)
                        stop_requested = True
                        break

                    images = batch["image"].to(device)
                    targets = batch.get("target_heatmap", batch.get("point_heatmap")).to(device)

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
                    _save_last(
                        last_completed_epoch,
                        {"epoch": last_completed_epoch, "step": global_step, "train_loss": last_train_loss},
                    )
                    _emit_status("stopped", last_completed_epoch)
                    logger.info("Training stopped cleanly at completed epoch %d.", last_completed_epoch)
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
                val_err = float(summary["mean_localization_error_px"])

                row = {
                    "epoch": epoch,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "train_loss": last_train_loss,
                    "val_loss": last_val_loss,
                    "mean_localization_error_px": round(val_err, 4),
                    "precision": round(summary["precision"], 4),
                    "recall": round(summary["recall"], 4),
                    "pass_rate": round(summary["pass_rate"], 4),
                }
                writer.writerow(row)
                csv_file.flush()
                history.append(row)
                last_completed_epoch = epoch

                if val_err < best_val_err:
                    best_val_err = val_err

                extra_meta = {
                    "global_step": global_step,
                    "best_val_err": best_val_err,
                    "elapsed_sec": _elapsed(),
                }
                # Always save latest state every epoch for seamless interrupt/resume
                _save_last(epoch, row)
                # Retain only the top-K best epoch checkpoints (and mirror #1 to best_model.pt)
                kept = update_top_k_checkpoints(
                    ckpt_dir=ckpt_dir,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    score=val_err,
                    metrics=row,
                    keep_k=keep_best_k,
                    extra=extra_meta,
                    lower_is_better=True,
                )

                save_every = int(train_cfg.get("save_every_epochs", 0))
                if save_every > 0 and epoch % save_every == 0:
                    save_checkpoint(model, optimizer, epoch, row, ckpt_dir / f"epoch_{epoch:03d}.pt", extra=extra_meta)

                logger.info(
                    "Epoch %d/%d | train_loss=%.6f val_loss=%.6f loc_err=%.3fpx pass_rate=%.3f | top_%d=%s",
                    epoch,
                    epochs,
                    row["train_loss"],
                    row["val_loss"],
                    row["mean_localization_error_px"],
                    row["pass_rate"],
                    keep_best_k,
                    [e["epoch"] for e in kept],
                )

                _write_json_atomic(exp_dir / "val_predictions.json", {"epoch": epoch, "records": val_out["records"]})
                _emit_status("running", epoch)
    except KeyboardInterrupt:
        stop_requested = True
        _save_last(
            last_completed_epoch,
            {"epoch": last_completed_epoch, "step": global_step, "train_loss": last_train_loss},
        )
        _emit_status("stopped", last_completed_epoch)
        logger.info("Training interrupted (KeyboardInterrupt); saved last_checkpoint.pt at epoch %d.", last_completed_epoch)

    if not stop_requested:
        _emit_status("completed", max(last_completed_epoch, epochs))

    leaderboard_path = ckpt_dir / "best_checkpoints.json"
    best_list = []
    if leaderboard_path.exists():
        try:
            with leaderboard_path.open("r", encoding="utf-8") as f:
                best_list = json.load(f).get("best_checkpoints", [])
        except (OSError, json.JSONDecodeError):
            best_list = []

    report = {
        "experiment_id": exp_cfg["id"],
        "stage": exp_cfg["stage"],
        "hypothesis": exp_cfg.get("hypothesis", ""),
        "status": "stopped" if stop_requested else "completed",
        "best_val_localization_error_px": best_val_err,
        "keep_best_k": keep_best_k,
        "best_checkpoints": best_list,
        "final_epoch": history[-1] if history else {},
    }
    _write_json_atomic(exp_dir / "report.json", report)

    for handler in list(logger.handlers):
        if hasattr(handler, "close"):
            handler.close()
        logger.removeHandler(handler)

    return report
