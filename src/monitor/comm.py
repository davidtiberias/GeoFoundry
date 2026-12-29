"""Process-decoupled communication layer between GeoTrainer and the desktop GUI."""

import csv
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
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


def write_json_atomic(path: Path, payload: Dict[str, Any], retries: int = 10) -> None:
    """Write JSON atomically with retry/backoff for transient Windows reader locks."""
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
                try:
                    with path.open("w", encoding="utf-8") as f:
                        json.dump(payload, f, indent=2)
                    if tmp_path.exists():
                        tmp_path.unlink()
                except OSError:
                    pass
                return
            time.sleep(0.03 * (attempt + 1))


def is_pid_running(pid: Optional[int]) -> bool:
    """Check whether a local process with the given PID is currently alive."""
    if pid is None or int(pid) <= 0:
        return False
    pid_int = int(pid)
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid_int)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return bool(ok and exit_code.value == STILL_ACTIVE)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid_int, 0)
        return True
    except OSError:
        return False


def _resolve_python_exe(project_root: Path) -> str:
    """Always use console python.exe (never pythonw.exe) so stdout/stderr logs are captured."""
    venv_py = project_root / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return str(venv_py)
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        sibling = exe.with_name("python.exe")
        if sibling.exists():
            return str(sibling)
    return str(exe)


class ExperimentReader:
    """Reads live and historical metrics, status, checkpoints, logs, and predictions."""

    def __init__(self, exp_dir: Path) -> None:
        self.exp_dir = Path(exp_dir)

    def read_status(self) -> Dict[str, Any]:
        """Return current training status enriched with live process liveness info."""
        data = read_json_safe(self.exp_dir / "status.json")
        if data is None:
            report = read_json_safe(self.exp_dir / "report.json")
            if report is not None:
                final_ep = report.get("final_epoch", {})
                data = {
                    "status": report.get("status", "completed"),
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
            else:
                data = {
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

        pid = data.get("pid")
        alive = is_pid_running(pid) if pid is not None else False
        raw_status = str(data.get("status", "idle")).lower()
        updated_at = data.get("updated_at")
        age_sec = (time.time() - float(updated_at)) if updated_at is not None else None

        data["process_alive"] = alive
        data["heartbeat_age_sec"] = round(age_sec, 1) if age_sec is not None else None

        # Detect dead/crashed runs clearly instead of leaving UI stuck on RUNNING
        if raw_status in ("starting", "running", "paused"):
            if pid is not None and not alive:
                data["display_status"] = "EXITED / STOPPED (check log)"
            elif pid is None and age_sec is not None and age_sec > 30:
                data["display_status"] = "STALE (no live PID)"
            elif alive:
                data["display_status"] = f"{raw_status.upper()} (PID {pid})"
            else:
                data["display_status"] = raw_status.upper()
        else:
            data["display_status"] = raw_status.upper()

        return data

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
        return sorted(ckpt_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)

    def find_resume_checkpoint(self) -> Optional[Path]:
        """Return last_checkpoint.pt (or legacy last.pt) if available for resuming."""
        ckpt_dir = self.exp_dir / "checkpoints"
        for name in ("last_checkpoint.pt", "last.pt"):
            candidate = ckpt_dir / name
            if candidate.exists():
                return candidate
        return None

    def read_val_predictions(self) -> List[Dict[str, Any]]:
        """Return latest validation sample records if available."""
        data = read_json_safe(self.exp_dir / "val_predictions.json")
        if data is None:
            return []
        return data.get("records", [])

    def read_recent_logs(self, max_lines: int = 8) -> str:
        """Return the tail of train.log and any errors from launcher.log."""
        lines: List[str] = []
        for fname in ("train.log", "launcher.log"):
            fpath = self.exp_dir / fname
            if fpath.exists():
                try:
                    content = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
                    if content:
                        tail = content[-max_lines:]
                        lines.append(f"--- {fname} ---")
                        lines.extend(tail)
                except OSError:
                    pass
        if not lines:
            return "No training logs yet for this experiment directory."
        return "\n".join(lines[-max_lines * 2 :])


class TrainingController:
    """Sends non-blocking control commands and launches detached training subprocesses."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root)

    def start_training(
        self,
        config_path: Path,
        exp_dir: Optional[Path] = None,
        resume: bool = False,
        epochs: Optional[int] = None,
        init_from: Optional[Path] = None,
        extra_args: Optional[List[str]] = None,
    ) -> subprocess.Popen:
        """Launch scripts/train.py independently with stdout/stderr logged to launcher.log."""
        py_exe = _resolve_python_exe(self.project_root)
        cmd = [py_exe, "-u", "scripts/train.py", "--config", str(config_path)]
        if epochs is not None:
            cmd.extend(["--epochs", str(int(epochs))])
        if extra_args:
            cmd.extend(extra_args)
        if resume:
            cmd.append("--resume")
        elif init_from is not None:
            cmd.extend(["--init-from", str(init_from)])

        log_handle = None
        if exp_dir is not None:
            exp_dir = Path(exp_dir)
            exp_dir.mkdir(parents=True, exist_ok=True)
            # Clear any stale stop command before launching a new run
            ctrl = exp_dir / "control.json"
            if ctrl.exists():
                try:
                    ctrl.unlink()
                except OSError:
                    pass
            launcher_log = exp_dir / "launcher.log"
            log_handle = launcher_log.open("a", encoding="utf-8")
            log_handle.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] Launching: {' '.join(cmd)}\n")
            log_handle.flush()

        kwargs: Dict[str, Any] = {
            "cwd": str(self.project_root),
            "stdout": log_handle if log_handle is not None else subprocess.DEVNULL,
            "stderr": subprocess.STDOUT if log_handle is not None else subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True

        proc = subprocess.Popen(cmd, **kwargs)
        if log_handle is not None:
            log_handle.close()

        if exp_dir is not None:
            # Record PID immediately so the monitor tracks liveness before PyTorch finishes importing
            existing = read_json_safe(exp_dir / "status.json") or {}
            existing.update(
                {
                    "status": "starting",
                    "pid": proc.pid,
                    "updated_at": time.time(),
                }
            )
            write_json_atomic(exp_dir / "status.json", existing)

        return proc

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
