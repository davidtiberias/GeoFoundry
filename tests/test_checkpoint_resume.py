"""Tests for atomic top-3 checkpoint retention and seamless interrupt/resume training."""

import copy
import csv
import json
from pathlib import Path

import torch

from scripts.generate_dataset import generate_split
from src.models.point_detector import PointDetector
from src.training.checkpoint import (
    load_checkpoint,
    load_training_checkpoint,
    update_top_k_checkpoints,
)
from src.training.train import train_stage_01
from src.utils.config import load_config


def test_top_k_keeps_only_best_3_and_mirrors_best_model(tmp_path: Path):
    ckpt_dir = tmp_path / "checkpoints"
    model = PointDetector(in_channels=1, base_channels=8)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    scores = [(1, 5.0), (2, 3.0), (3, 4.0), (4, 1.0), (5, 2.0), (6, 6.0)]
    kept = []
    for epoch, score in scores:
        kept = update_top_k_checkpoints(
            ckpt_dir=ckpt_dir,
            model=model,
            optimizer=opt,
            epoch=epoch,
            score=score,
            metrics={"epoch": epoch, "val_err": score},
            keep_k=3,
            extra={"global_step": epoch * 10, "best_val_err": min(s for e, s in scores if e <= epoch)},
            lower_is_better=True,
        )

    assert len(kept) == 3
    assert [e["epoch"] for e in kept] == [4, 5, 2]
    assert [e["score"] for e in kept] == [1.0, 2.0, 3.0]

    best_files = sorted(ckpt_dir.glob("best_epoch_*.pt"))
    assert len(best_files) == 3
    assert (ckpt_dir / "best_model.pt").exists()

    # Verify inference loader (weights_only=True) works cleanly on mirrored best_model.pt
    eval_model = PointDetector(in_channels=1, base_channels=8)
    loaded = load_checkpoint(ckpt_dir / "best_model.pt", eval_model, device="cpu")
    assert loaded["epoch"] == 4


def test_interrupt_and_resume_preserves_history_and_caps_best_3(tmp_path: Path):
    ds_cfg = {
        "name": "single_point_resume_test",
        "stage": 1,
        "resolution": {"width": 128, "height": 128},
        "geometry": {
            "type": "point",
            "count": 1,
            "position": {"random": True, "margin": 8, "subpixel": True},
            "radius": {"min": 1.0, "max": 4.0},
        },
        "rendering": {
            "background": 255,
            "foreground": {"min": 0, "max": 40},
            "antialiasing": True,
            "supersampling": 4,
        },
    }
    ds_root = tmp_path / "ds"
    generate_split("training", count=8, base_seed=100000, dataset_cfg=ds_cfg, root_dir=ds_root)
    generate_split("validation", count=4, base_seed=200000, dataset_cfg=ds_cfg, root_dir=ds_root)

    exp_dir = tmp_path / "exp"
    cfg = {
        "experiment": {
            "id": "resume_test",
            "stage": 1,
            "hypothesis": "test resume",
            "seed": 12345,
            "output_dir": str(exp_dir),
        },
        "dataset": {
            **ds_cfg,
            "root_dir": str(ds_root),
        },
        "model": {"in_channels": 1, "base_channels": 4, "heatmap_sigma": 2.5},
        "training": {
            "device": "cpu",
            "epochs": 2,
            "batch_size": 4,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "keep_best_k": 3,
            "num_workers": 0,
            "deterministic": True,
        },
        "evaluation": {"confidence_threshold": 0.3, "tolerance_px": 2.0},
    }

    # Phase 1: run 2 epochs
    cfg["training"]["epochs"] = 2
    report1 = train_stage_01(cfg)
    assert report1["status"] == "completed"
    last_ckpt = exp_dir / "checkpoints" / "last_checkpoint.pt"
    assert last_ckpt.exists()

    # Confirm resume metadata stored inside last_checkpoint.pt
    probe_model = PointDetector(in_channels=1, base_channels=4)
    state = load_training_checkpoint(last_ckpt, probe_model, device="cpu")
    assert state["epoch"] == 2
    assert state["global_step"] == 4

    # Phase 2: extend target to 4 epochs and resume from last_checkpoint.pt
    cfg["training"]["epochs"] = 4
    report2 = train_stage_01(cfg, resume_from=last_ckpt)
    assert report2["status"] == "completed"

    metrics_path = exp_dir / "metrics" / "metrics.csv"
    with metrics_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3, 4]

    ckpt_dir = exp_dir / "checkpoints"
    best_files = list(ckpt_dir.glob("best_epoch_*.pt"))
    assert 1 <= len(best_files) <= 3
    assert (ckpt_dir / "best_model.pt").exists()
    assert (ckpt_dir / "last_checkpoint.pt").exists()
    with (ckpt_dir / "best_checkpoints.json").open("r", encoding="utf-8") as f:
        lb = json.load(f)["best_checkpoints"]
    assert len(lb) == len(best_files)
    assert lb[0]["score"] == min(e["score"] for e in lb)
