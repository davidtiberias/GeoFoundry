"""Tests for the Native Desktop AI Training Monitor and its communication layer."""

import csv
import json
from pathlib import Path
import tkinter as tk

from src.monitor.app import TrainingMonitorApp, _middle_ellipsis, _resolve_default_checkpoint
from src.monitor.comm import ExperimentReader, TrainingController, get_system_stats, write_json_atomic


def test_experiment_reader_handles_missing_and_live_runs(tmp_path: Path):
    exp_dir = tmp_path / "exp_001"
    reader = ExperimentReader(exp_dir)

    idle = reader.read_status()
    assert idle["status"] == "idle"
    assert reader.read_metrics() == []
    assert reader.list_checkpoints() == []

    exp_dir.mkdir(parents=True)
    write_json_atomic(exp_dir / "status.json", {"status": "running", "epoch": 3, "total_epochs": 15})
    assert reader.read_status()["status"] == "running"
    assert reader.read_status()["epoch"] == 3

    with (exp_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "learning_rate", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerow({"epoch": 1, "learning_rate": 0.001, "train_loss": 0.25, "val_loss": 0.21})

    rows = reader.read_metrics()
    assert len(rows) == 1
    assert rows[0]["train_loss"] == 0.25


def test_training_controller_writes_control_command(tmp_path: Path):
    TrainingController.send_command(tmp_path, "pause")
    with (tmp_path / "control.json").open("r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["command"] == "pause"


def test_system_stats_returns_strings():
    stats = get_system_stats()
    assert "ram" in stats and isinstance(stats["ram"], str)
    assert "compute" in stats and isinstance(stats["compute"], str)


def test_native_monitor_window_builds_and_refreshes():
    root = tk.Tk()
    root.withdraw()
    try:
        app = TrainingMonitorApp(root, project_root=Path("."))
        app.refresh_all()
        assert app.overview_vars["status"].get() != ""
        # Verify dirty indicator tracks overrides and resets cleanly
        assert "Clean" in app.settings_dirty_var.get()
        app.epochs_override_var.set("99")
        assert "Unsaved" in app.settings_dirty_var.get()
        app._sync_settings_from_config()
        assert "Clean" in app.settings_dirty_var.get()
        # Verify augmentation inputs toggle cleanly
        assert str(app.ds_blur_entry["state"]) == "disabled"
        app.ds_aug_preview_var.set(True)
        app._toggle_aug_controls()
        assert str(app.ds_blur_entry["state"]) == "normal"
    finally:
        root.destroy()


def test_path_ellipsis_and_checkpoint_lookup(tmp_path: Path):
    long_path = r"D:\Portable\Project\GeoFoundry\experiments\v2\D07\experiment_001"
    short = _middle_ellipsis(long_path, 34)
    assert "..." in short and "experiment_001" in short

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    legacy = ckpt_dir / "best.pt"
    legacy.write_bytes(b"old")
    assert _resolve_default_checkpoint(tmp_path) == legacy
    canonical = ckpt_dir / "best_model.pt"
    canonical.write_bytes(b"new")
    assert _resolve_default_checkpoint(tmp_path) == canonical
