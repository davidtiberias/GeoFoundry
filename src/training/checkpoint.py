"""Atomic model checkpointing, full-state resume, and top-K best checkpoint retention."""

import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, Any],
    path: Path,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Atomically save model state_dict, optimizer state, epoch, metrics, and optional metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }
    if extra:
        payload.update(extra)

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    for attempt in range(10):
        try:
            tmp_path.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05 * (attempt + 1))


def load_checkpoint(path: Path, model: nn.Module, device: str = "cpu") -> Dict[str, Any]:
    """Load model weights from a checkpoint file for inference/evaluation."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return ckpt


def load_training_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Load full training state (model, optimizer, epoch, metadata) for resuming."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Resume checkpoints may include metadata dicts/lists; weights_only=False supports local trusted files.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt


def _write_leaderboard_atomic(path: Path, entries: List[Dict[str, Any]]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump({"best_checkpoints": entries}, f, indent=2)
    for attempt in range(10):
        try:
            tmp_path.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                return
            time.sleep(0.03 * (attempt + 1))


def _atomic_copy(src: Path, dst: Path) -> None:
    tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp_dst)
    for attempt in range(10):
        try:
            tmp_dst.replace(dst)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05 * (attempt + 1))


def update_top_k_checkpoints(
    ckpt_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    score: float,
    metrics: Dict[str, Any],
    keep_k: int = 3,
    extra: Optional[Dict[str, Any]] = None,
    lower_is_better: bool = True,
) -> List[Dict[str, Any]]:
    """Save epoch checkpoint if it qualifies for the top-K best models and prune the rest.

    Also mirrors rank #1 to ``best_model.pt`` so downstream evaluation/promotion stays unchanged.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    leaderboard_path = ckpt_dir / "best_checkpoints.json"

    entries: List[Dict[str, Any]] = []
    if leaderboard_path.exists():
        try:
            with leaderboard_path.open("r", encoding="utf-8") as f:
                raw = json.load(f).get("best_checkpoints", [])
            entries = [e for e in raw if (ckpt_dir / e["file"]).exists()]
        except (OSError, json.JSONDecodeError):
            entries = []

    keep_k = max(1, int(keep_k))
    is_better = (
        (lambda a, b: a < b) if lower_is_better else (lambda a, b: a > b)
    )

    entries.sort(key=lambda e: float(e["score"]), reverse=not lower_is_better)
    qualifies = len(entries) < keep_k or is_better(float(score), float(entries[-1]["score"]))
    if not qualifies:
        return entries

    filename = f"best_epoch_{int(epoch):03d}_score_{float(score):.4f}.pt"
    ckpt_path = ckpt_dir / filename
    save_checkpoint(model, optimizer, epoch, metrics, ckpt_path, extra=extra)

    # Replace any existing entry for the same epoch/filename before re-sorting
    entries = [e for e in entries if e["file"] != filename]
    entries.append(
        {
            "file": filename,
            "epoch": int(epoch),
            "score": round(float(score), 6),
        }
    )
    entries.sort(key=lambda e: float(e["score"]), reverse=not lower_is_better)

    kept = entries[:keep_k]
    evicted = entries[keep_k:]
    for old in evicted:
        old_path = ckpt_dir / old["file"]
        try:
            if old_path.exists():
                old_path.unlink()
        except OSError:
            pass

    # Mirror rank #1 to best_model.pt atomically
    best_src = ckpt_dir / kept[0]["file"]
    if best_src.exists():
        _atomic_copy(best_src, ckpt_dir / "best_model.pt")

    _write_leaderboard_atomic(leaderboard_path, kept)
    return kept
