"""Multi-head training loop for GeoMind (shared encoder + point_head + line_head).

Supports single v2 configs (D01-D10) AND joint multi-dataset replay (ALL.yaml)
using per-sample active_heads loss masking so point-only, line-only, and mixed
samples never erase each other's heads.
"""

import csv
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from src.data.packed_dataset import PACKED_FILENAME, PackedGeoV2Dataset
from src.data.v2_dataset import GeoV2Dataset, collate_geov2_batch
from src.evaluation.line_metrics import evaluate_line_mask_batch, summarize_line_metrics
from src.evaluation.metrics import evaluate_multi_point_batch, summarize_multi_point_metrics
from src.models.multi_head_detector import MultiHeadGeoDetector
from src.training.checkpoint import (
    load_training_checkpoint,
    save_checkpoint,
    update_top_k_checkpoints,
)
from src.training.train import (
    _clear_control_command,
    _load_existing_metrics,
    _read_control_command,
    _write_json_atomic,
    normalize_training_config,
    resolve_device,
)
from src.utils.config import save_config
from src.utils.logging import get_logger
from src.utils.seed import set_global_seed


def _load_transfer_weights_flexible(
    model: MultiHeadGeoDetector,
    ckpt_path: Path,
    device: str,
) -> Dict[str, Any]:
    """Load compatible weights from either a MultiHeadGeoDetector or a PointDetector checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src_state = ckpt.get("model_state_dict", ckpt)
    dst_state = model.state_dict()
    loaded = {}

    for k, v in src_state.items():
        if k in dst_state and dst_state[k].shape == v.shape:
            loaded[k] = v
        elif k.startswith("head."):
            mapped = "point_head." + k[len("head."):]
            if mapped in dst_state and dst_state[mapped].shape == v.shape:
                loaded[mapped] = v

    dst_state.update(loaded)
    model.load_state_dict(dst_state)
    return {"source_epoch": ckpt.get("epoch", "?"), "loaded_tensors": len(loaded), "total_tensors": len(dst_state)}


def _masked_multihead_loss(
    preds: Dict[str, torch.Tensor],
    gt_pt_hm: torch.Tensor,
    gt_ln_m: torch.Tensor,
    gt_ep_hm: torch.Tensor,
    active_heads_batch: List[List[str]],
    supervise_points: bool,
    supervise_lines: bool,
    device: str,
) -> Tuple[torch.Tensor, float, float]:
    """Compute per-sample MSE loss masked strictly by each sample's active_heads."""
    bsz = gt_pt_hm.shape[0]
    pt_mask = torch.tensor(
        [1.0 if (supervise_points and "point" in ah) else 0.0 for ah in active_heads_batch],
        dtype=torch.float32,
        device=device,
    ).view(bsz, 1, 1, 1)
    ln_mask = torch.tensor(
        [1.0 if (supervise_lines and "line" in ah) else 0.0 for ah in active_heads_batch],
        dtype=torch.float32,
        device=device,
    ).view(bsz, 1, 1, 1)

    total_loss = torch.tensor(0.0, device=device)
    pt_loss_val = 0.0
    ln_loss_val = 0.0

    pt_denom = float(pt_mask.sum().item())
    if pt_denom > 0.0:
        per_sample_pt = ((preds["point_heatmap"] - gt_pt_hm) ** 2).mean(dim=(1, 2, 3), keepdim=True)
        pt_loss = (per_sample_pt * pt_mask).sum() / pt_denom
        total_loss = total_loss + pt_loss
        pt_loss_val = float(pt_loss.item())

    ln_denom = float(ln_mask.sum().item())
    if ln_denom > 0.0:
        per_sample_lm = ((preds["line_mask"] - gt_ln_m) ** 2).mean(dim=(1, 2, 3), keepdim=True)
        per_sample_ep = ((preds["endpoint_heatmap"] - gt_ep_hm) ** 2).mean(dim=(1, 2, 3), keepdim=True)
        ln_loss = ((per_sample_lm + 0.5 * per_sample_ep) * ln_mask).sum() / ln_denom
        total_loss = total_loss + ln_loss
        ln_loss_val = float(ln_loss.item())

    return total_loss, pt_loss_val, ln_loss_val


def _load_one_split(
    split_dir: Path,
    in_channels: int,
    sigma: float,
    use_packed: bool,
    randomize_feed: bool,
) -> Dataset:
    packed_path = split_dir / PACKED_FILENAME
    if use_packed and packed_path.exists():
        return PackedGeoV2Dataset(
            packed_path,
            in_channels=in_channels,
            point_sigma=sigma,
            randomize_feed=randomize_feed,
        )
    return GeoV2Dataset(
        split_dir,
        in_channels=in_channels,
        point_sigma=sigma,
        randomize_feed=randomize_feed,
    )


def _build_split_dataset(
    ds_cfg: Dict[str, Any],
    split_name: str,
    in_channels: int,
    sigma: float,
    use_packed: bool = True,
    randomize_feed: bool = False,
) -> Tuple[Dataset, List[int]]:
    roots = ds_cfg.get("dataset_roots")
    if roots:
        parts = []
        lengths: List[int] = []
        for r in roots:
            split_dir = Path(r) / split_name
            if (split_dir / PACKED_FILENAME).exists() or (split_dir / "manifest.json").exists():
                ds = _load_one_split(split_dir, in_channels, sigma, use_packed, randomize_feed)
                parts.append(ds)
                lengths.append(len(ds))
        if not parts:
            raise FileNotFoundError(f"No valid '{split_name}' splits found in dataset_roots: {roots}")
        return (ConcatDataset(parts) if len(parts) > 1 else parts[0]), lengths

    ds = _load_one_split(Path(ds_cfg["root_dir"]) / split_name, in_channels, sigma, use_packed, randomize_feed)
    return ds, [len(ds)]


def _build_balanced_sampler(part_lengths: List[int]) -> Optional[WeightedRandomSampler]:
    if len(part_lengths) <= 1:
        return None
    weights: List[float] = []
    for n in part_lengths:
        if n > 0:
            weights.extend([1.0 / float(n)] * n)
    return WeightedRandomSampler(weights=weights, num_samples=sum(part_lengths), replacement=True)


@torch.no_grad()
def _validate_multihead(
    model: MultiHeadGeoDetector,
    loader: DataLoader,
    device: str,
    conf_thresh: float,
    tol_px: float,
    min_peak_dist: int,
    supervise_points: bool,
    supervise_lines: bool,
) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_pt_loss = 0.0
    total_ln_loss = 0.0
    batches = 0
    pt_records: List[Dict[str, Any]] = []
    ln_records: List[Dict[str, Any]] = []

    for batch in loader:
        images = batch["image"].to(device)
        gt_pt_hm = batch["point_heatmap"].to(device)
        gt_ln_m = batch["line_mask"].to(device)
        gt_ep_hm = batch["endpoint_heatmap"].to(device)
        active_heads_batch = batch["active_heads"]

        preds = model(images)
        loss, pt_lv, ln_lv = _masked_multihead_loss(
            preds=preds,
            gt_pt_hm=gt_pt_hm,
            gt_ln_m=gt_ln_m,
            gt_ep_hm=gt_ep_hm,
            active_heads_batch=active_heads_batch,
            supervise_points=supervise_points,
            supervise_lines=supervise_lines,
            device=device,
        )
        total_loss += float(loss.item())
        total_pt_loss += pt_lv
        total_ln_loss += ln_lv
        batches += 1

        pt_idxs = [i for i, ah in enumerate(active_heads_batch) if supervise_points and "point" in ah]
        if pt_idxs:
            pt_hms = preds["point_heatmap"].squeeze(1).cpu().numpy()[pt_idxs]
            gt_pts_sub = [batch["gt_points"][i].numpy() for i in pt_idxs]
            sids_sub = [batch["sample_id"][i] for i in pt_idxs]
            pt_records.extend(
                evaluate_multi_point_batch(
                    pred_heatmaps=pt_hms,
                    gt_points_list=gt_pts_sub,
                    sample_ids=sids_sub,
                    confidence_threshold=conf_thresh,
                    tolerance_px=tol_px,
                    min_peak_distance=min_peak_dist,
                )
            )

        ln_idxs = [i for i, ah in enumerate(active_heads_batch) if supervise_lines and "line" in ah]
        if ln_idxs:
            ln_preds = preds["line_mask"].squeeze(1).cpu().numpy()[ln_idxs]
            ln_tgts = gt_ln_m.squeeze(1).cpu().numpy()[ln_idxs]
            ep_preds = preds["endpoint_heatmap"].squeeze(1).cpu().numpy()[ln_idxs]
            gt_lines_sub = [batch["gt_lines"][i].numpy() for i in ln_idxs]
            sids_sub = [batch["sample_id"][i] for i in ln_idxs]
            ln_records.extend(
                evaluate_line_mask_batch(
                    pred_masks=ln_preds,
                    target_masks=ln_tgts,
                    sample_ids=sids_sub,
                    pred_endpoints=ep_preds,
                    gt_lines_list=gt_lines_sub,
                    endpoint_threshold=conf_thresh,
                    min_peak_distance=min_peak_dist,
                )
            )

    pt_sum = summarize_multi_point_metrics(pt_records) if pt_records else {}
    ln_sum = summarize_line_metrics(ln_records) if ln_records else {}
    denom = max(1, batches)

    if pt_records and ln_records:
        precision = 0.5 * (pt_sum.get("precision", 0.0) + ln_sum.get("mean_iou", 0.0))
        recall = 0.5 * (pt_sum.get("recall", 0.0) + ln_sum.get("mean_dice", 0.0))
        pass_rate = 0.5 * (pt_sum.get("pass_rate", 0.0) + ln_sum.get("pass_rate", 0.0))
        loc_err = float(pt_sum.get("mean_localization_error_px", 0.0))
    elif ln_records:
        precision = ln_sum.get("mean_iou", 0.0)
        recall = ln_sum.get("mean_dice", 0.0)
        pass_rate = ln_sum.get("pass_rate", 0.0)
        loc_err = 0.0
    else:
        precision = pt_sum.get("precision", 0.0)
        recall = pt_sum.get("recall", 0.0)
        pass_rate = pt_sum.get("pass_rate", 0.0)
        loc_err = float(pt_sum.get("mean_localization_error_px", 0.0))

    return {
        "summary": {
            "val_loss": total_loss / denom,
            "val_point_loss": total_pt_loss / denom if pt_records else 0.0,
            "val_line_loss": total_ln_loss / denom if ln_records else 0.0,
            "mean_localization_error_px": loc_err,
            "line_iou": ln_sum.get("mean_iou", 0.0),
            "line_dice": ln_sum.get("mean_dice", 0.0),
            "precision": precision,
            "recall": recall,
            "pass_rate": pass_rate,
        },
        "point_records": pt_records,
        "line_records": ln_records,
    }


def train_v2_multihead(
    config: Dict[str, Any],
    resume_from: Optional[Path] = None,
    init_from: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute or resume a multi-head (point + line) or joint replay (D01-D08) experiment."""
    config = normalize_training_config(config)
    exp_cfg = config["experiment"]
    ds_cfg = config["dataset"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    geom_cfg = config.get("geometry", {})

    supervise_points = bool(geom_cfg.get("points", {}).get("enabled", True))
    supervise_lines = bool(geom_cfg.get("lines", {}).get("enabled", False))

    exp_dir = Path(exp_cfg["output_dir"])
    ckpt_dir = exp_dir / "checkpoints"
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("GeoTrainerV2", log_file=exp_dir / "train.log")

    seed = int(exp_cfg["seed"])
    set_global_seed(seed, deterministic=bool(train_cfg.get("deterministic", True)))
    save_config(config, exp_dir / "config.yaml")

    in_channels = int(model_cfg.get("in_channels", ds_cfg.get("resolution", {}).get("channels", 3)))
    sigma = float(model_cfg.get("heatmap_sigma", 2.5))

    use_packed = bool(train_cfg.get("use_packed", True))
    randomize_feed = bool(train_cfg.get("randomize_feed", False))
    balanced_sampling = bool(train_cfg.get("balanced_sampling", True))

    train_ds, train_part_lengths = _build_split_dataset(
        ds_cfg,
        "training",
        in_channels=in_channels,
        sigma=sigma,
        use_packed=use_packed,
        randomize_feed=randomize_feed,
    )
    # Keep validation strictly unaugmented and deterministic
    val_ds, _val_part_lengths = _build_split_dataset(
        ds_cfg,
        "validation",
        in_channels=in_channels,
        sigma=sigma,
        use_packed=use_packed,
        randomize_feed=False,
    )

    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg.get("num_workers", 0))
    sampler = _build_balanced_sampler(train_part_lengths) if balanced_sampling else None
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_geov2_batch,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_geov2_batch
    )

    device = resolve_device(train_cfg.get("device", "auto"))
    model = MultiHeadGeoDetector(
        in_channels=in_channels,
        base_channels=int(model_cfg.get("base_channels", 16)),
    ).to(device)
    packed_active = (
        isinstance(train_ds, PackedGeoV2Dataset)
        or (isinstance(train_ds, ConcatDataset) and any(isinstance(p, PackedGeoV2Dataset) for p in train_ds.datasets))
    )
    logger.info(
        "MultiHeadGeoDetector | device=%s | train=%d val=%d | pts=%s lines=%s | packed=%s randomize=%s balanced=%s",
        device,
        len(train_ds),
        len(val_ds),
        supervise_points,
        supervise_lines,
        packed_active,
        randomize_feed,
        sampler is not None,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )

    epochs = int(train_cfg["epochs"])
    keep_best_k = max(1, int(train_cfg.get("keep_best_k", 3)))
    conf_thresh = float(eval_cfg.get("confidence_threshold", 0.35))
    tol_px = float(eval_cfg.get("tolerance_px", 2.0))
    min_peak_dist = int(eval_cfg.get("min_peak_distance", 5))

    metrics_dir = exp_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "metrics.csv"
    status_path = exp_dir / "status.json"
    control_path = exp_dir / "control.json"

    start_epoch = 1
    last_completed_epoch = 0
    best_val_loss = float("inf")
    global_step = 0
    prev_elapsed_sec = 0.0
    history: List[Dict[str, Any]] = []
    resumed = False

    if init_from is not None and resume_from is None:
        init_path = Path(init_from)
        if init_path.exists():
            info = _load_transfer_weights_flexible(model, init_path, device=device)
            logger.info(
                "Transferred %d/%d tensors from %s (source epoch %s) at epoch 1.",
                info["loaded_tensors"],
                info["total_tensors"],
                init_path,
                info["source_epoch"],
            )
        else:
            logger.warning("Init checkpoint %s not found; starting from scratch.", init_path)

    if resume_from is not None and Path(resume_from).exists():
        ckpt = load_training_checkpoint(Path(resume_from), model=model, optimizer=optimizer, device=device)
        last_completed_epoch = int(ckpt.get("epoch", 0))
        start_epoch = last_completed_epoch + 1
        global_step = int(ckpt.get("global_step", last_completed_epoch * max(1, len(train_loader))))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        prev_elapsed_sec = float(ckpt.get("elapsed_sec", 0.0))
        history = _load_existing_metrics(metrics_path)
        resumed = True
        logger.info("Resumed multi-head run from %s at epoch %d/%d", resume_from, start_epoch, epochs)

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
                "architecture": "multi_head",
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
                "best_val_score": None if best_val_loss == float("inf") else round(best_val_loss, 6),
                "keep_best_k": keep_best_k,
                "device": device,
                "updated_at": time.time(),
            },
        )

    def _save_last(epoch_done: int, metrics_payload: Dict[str, Any]) -> None:
        save_checkpoint(
            model,
            optimizer,
            epoch_done,
            metrics_payload,
            ckpt_dir / "last_checkpoint.pt",
            extra={
                "architecture": "multi_head",
                "global_step": global_step,
                "best_val_loss": best_val_loss,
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
        "line_iou",
        "line_dice",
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
                        if _read_control_command(control_path) == "resume":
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
                    gt_pt_hm = batch["point_heatmap"].to(device)
                    gt_ln_m = batch["line_mask"].to(device)
                    gt_ep_hm = batch["endpoint_heatmap"].to(device)

                    optimizer.zero_grad()
                    preds = model(images)
                    loss, _pt_lv, _ln_lv = _masked_multihead_loss(
                        preds=preds,
                        gt_pt_hm=gt_pt_hm,
                        gt_ln_m=gt_ln_m,
                        gt_ep_hm=gt_ep_hm,
                        active_heads_batch=batch["active_heads"],
                        supervise_points=supervise_points,
                        supervise_lines=supervise_lines,
                        device=device,
                    )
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
                    logger.info("Training stopped cleanly at epoch %d.", last_completed_epoch)
                    break

                train_loss = running_loss / max(1, batches)
                last_train_loss = round(train_loss, 6)
                val_out = _validate_multihead(
                    model=model,
                    loader=val_loader,
                    device=device,
                    conf_thresh=conf_thresh,
                    tol_px=tol_px,
                    min_peak_dist=min_peak_dist,
                    supervise_points=supervise_points,
                    supervise_lines=supervise_lines,
                )
                summary = val_out["summary"]
                val_loss = float(summary["val_loss"])
                last_val_loss = round(val_loss, 6)

                row = {
                    "epoch": epoch,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "train_loss": last_train_loss,
                    "val_loss": last_val_loss,
                    "mean_localization_error_px": round(summary["mean_localization_error_px"], 4),
                    "line_iou": round(summary["line_iou"], 4),
                    "line_dice": round(summary["line_dice"], 4),
                    "precision": round(summary["precision"], 4),
                    "recall": round(summary["recall"], 4),
                    "pass_rate": round(summary["pass_rate"], 4),
                }
                writer.writerow(row)
                csv_file.flush()
                history.append(row)
                last_completed_epoch = epoch

                if val_loss < best_val_loss:
                    best_val_loss = val_loss

                extra_meta = {
                    "architecture": "multi_head",
                    "global_step": global_step,
                    "best_val_loss": best_val_loss,
                    "elapsed_sec": _elapsed(),
                }
                _save_last(epoch, row)
                kept = update_top_k_checkpoints(
                    ckpt_dir=ckpt_dir,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    score=val_loss,
                    metrics=row,
                    keep_k=keep_best_k,
                    extra=extra_meta,
                    lower_is_better=True,
                )
                logger.info(
                    "Epoch %d/%d | train_loss=%.6f val_loss=%.6f pt_err=%.3fpx iou=%.3f pass=%.3f | top_%d=%s",
                    epoch,
                    epochs,
                    row["train_loss"],
                    row["val_loss"],
                    row["mean_localization_error_px"],
                    row["line_iou"],
                    row["pass_rate"],
                    keep_best_k,
                    [e["epoch"] for e in kept],
                )
                merged_records: Dict[str, Dict[str, Any]] = {}
                for pr in val_out["point_records"]:
                    merged_records[pr["sample_id"]] = dict(pr)
                for lr in val_out["line_records"]:
                    sid = lr["sample_id"]
                    if sid in merged_records:
                        pt_ok = merged_records[sid]["status"] == "PASSED"
                        ln_ok = lr["status"] == "PASSED"
                        merged_records[sid]["iou"] = lr["iou"]
                        merged_records[sid]["dice"] = lr["dice"]
                        if "ep_precision" in lr:
                            merged_records[sid]["ep_precision"] = lr["ep_precision"]
                            merged_records[sid]["ep_recall"] = lr["ep_recall"]
                        merged_records[sid]["status"] = "PASSED" if (pt_ok and ln_ok) else "FAILED"
                    else:
                        merged_records[sid] = dict(lr)

                _write_json_atomic(
                    exp_dir / "val_predictions.json",
                    {
                        "epoch": epoch,
                        "records": list(merged_records.values()),
                        "point_records": val_out["point_records"],
                        "line_records": val_out["line_records"],
                    },
                )
                _emit_status("running", epoch)
    except KeyboardInterrupt:
        stop_requested = True
        _save_last(
            last_completed_epoch,
            {"epoch": last_completed_epoch, "step": global_step, "train_loss": last_train_loss},
        )
        _emit_status("stopped", last_completed_epoch)

    if not stop_requested:
        _emit_status("completed", max(last_completed_epoch, epochs))

    report = {
        "experiment_id": exp_cfg["id"],
        "stage": exp_cfg["stage"],
        "architecture": "multi_head",
        "status": "stopped" if stop_requested else "completed",
        "best_val_loss": best_val_loss,
        "keep_best_k": keep_best_k,
        "final_epoch": history[-1] if history else {},
    }
    _write_json_atomic(exp_dir / "report.json", report)

    for handler in list(logger.handlers):
        if hasattr(handler, "close"):
            handler.close()
        logger.removeHandler(handler)
    return report
