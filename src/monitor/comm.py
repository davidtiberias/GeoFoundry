"""Process-decoupled communication layer between GeoTrainer and the desktop GUI."""

import csv
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional

import torch


def read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    """Read JSON safely, returning None on missing or transiently locked files."""
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically via temp file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(path)


class ExperimentReader:
    """Reads live and historical metrics, status, checkpoints, and predictions."""

    def __init__(self, exp_dir: Path) -> None:
        self.exp_dir = Path(exp_dir)

    def read_status(self) -> Dict[str, Any]:
        """Return current training status or sensible defaults for historical/empty runs."""
        data = read_json_safe(self.exp_dir / "status.json")
        if data is not None:
            return data

        report = read_json_safe(self.exp_dir / "report.json")
        if report is not None:
            final_ep = report.get("final_epoch", {})
            return {
                "status": "completed",
                "experiment_id": report.get("experiment_id", self.exp_dir.name),
                "stage": report.get("stage", 1),
                "epoch": final_ep.get("epoch", 0),
                "total_epochs": final_ep.get("epoch", 0),
                "step": 0,
                "total_steps": 0,
                "elapsed_sec": None,
                "eta_sec": None,
                "learning_rate": final_ep.get("learning_rate"),
                "train_loss": final_ep.get("train_loss"),
                "val_loss": final_ep.get("val_loss"),
                "best_val_score": report.get("best_val_localization_error_px"),
                "device": "cpu",
            }

        return {
            "status": "idle",
            "experiment_id": self.exp_dir.name,
            "stage": 1,
            "epoch": 0,
            "total_epochs": 0,
            "step": 0,
            "total_steps": 0,
            "elapsed_sec": None,
            "eta_sec": None,
            "learning_rate": None,
            "train_loss": None,
            "val_loss": None,
            "best_val_score": None,
            "device": "cpu",
        }

    def read_metrics(self) -> List[Dict[str, float]]:
        """Parse metrics/metrics.csv (or legacy metrics.csv) into epoch dictionaries."""
        metrics_path = self.exp_dir / "metrics" / "metrics.csv"
        if not metrics_path.exists():
            metrics_path = self.exp_dir / "metrics.csv"
        if not metrics_path.exists():
            return []

        rows: List[Dict[str, float]] = []
        try:
            with metrics_path.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    parsed: Dict[str, float] = {}
                    for k, v in row.items():
                        if v is not None and v != "":
                            try:
                                parsed[k] = float(v)
                            except ValueError:
                                pass
                    if parsed:
                        rows.append(parsed)
        except OSError:
            return []
        return rows

    def list_checkpoints(self) -> List[Path]:
        """Return available .pt checkpoint files sorted by modification time (newest first)."""
        ckpt_dir = self.exp_dir / "checkpoints"
        if not ckpt_dir.exists():
            return []
        ckpts = sorted(ckpt_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        return ckpts

    def read_val_predictions(self) -> List[Dict[str, Any]]:
        """Return latest validation sample records if available."""
        data = read_json_safe(self.exp_dir / "val_predictions.json")
        if data is None:
            return []
        return data.get("records", [])


class TrainingController:
    """Sends non-blocking control commands and launches detached training subprocesses."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root)

    def start_training(self, config_path: Path, resume: bool = False) -> subprocess.Popen:
        """Launch scripts/train.py in an independent process that survives GUI close."""
        kwargs: Dict[str, Any] = {
            "cwd": str(self.project_root),
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        else:
            kwargs["start_new_session"] = True

        cmd = [sys.executable, "scripts/train.py", "--config", str(config_path)]
        if resume:
            cmd.append("--resume")
        return subprocess.Popen(cmd, **kwargs)

    @staticmethod
    def send_command(exp_dir: Path, command: str) -> None:
        """Write a control signal ('pause', 'resume', 'stop', 'save_checkpoint')."""
        write_json_atomic(exp_dir / "control.json", {"command": command})


def get_system_stats() -> Dict[str, str]:
    """Return lightweight RAM and GPU availability summary without external dependencies."""
    ram_str = "N/A"
    if os.name == "nt":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                used_gb = (stat.ullTotalPhys - stat.ullAvailPhys) / (1024 ** 3)
                total_gb = stat.ullTotalPhys / (1024 ** 3)
                ram_str = f"{used_gb:.1f}/{total_gb:.1f} GB ({stat.dwMemoryLoad}%)"
        except Exception:
            pass

    if torch.cuda.is_available():
        gpu_str = f"CUDA: {torch.cuda.get_device_name(0)}"
    else:
        gpu_str = f"CPU ({os.cpu_count() or '?'} cores)"

    return {"ram": ram_str, "compute": gpu_str}
