"""Native Desktop AI Training Monitor using Tkinter and Matplotlib TkAgg."""

import json
import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

from src.data.v2_generator import load_annotation_unified
from src.data.v2_renderer import apply_degradation_v2
from src.data.v2_validator import validate_split_v2
from src.data.validator import validate_split_directory
from src.evaluation.line_metrics import compute_dice, compute_mask_iou
from src.geometry.line import LineSegment2D, generate_line_mask_heatmap
from src.geometry.point import Point2D, match_points_one_to_one, points_within_bounds
from src.inference.predictor import GeometryPredictor
from src.monitor.comm import ExperimentReader, TrainingController, get_system_stats
from src.monitor.tab_generator import DatasetGeneratorTab
from src.monitor.tab_inference import InferenceTab
from src.training.train import normalize_training_config
from src.utils.config import load_config


# ---- Visual palette (cool-gray canvas, crisp white cards, 1px borders) ----
BG_WINDOW = "#f3f5f8"
BG_CARD = "#ffffff"
BG_CONSOLE = "#f6f8fa"
BG_PILL = "#eef2f6"
BORDER_COLOR = "#d8dee6"
TEXT_PRIMARY = "#1f2937"
TEXT_MUTED = "#5b6472"
ACCENT_BLUE = "#2563eb"
ACCENT_BLUE_HOVER = "#1d4ed8"
STATUS_COLORS = {
    "running": "#16a34a",
    "starting": "#16a34a",
    "resuming": "#16a34a",
    "transferring": "#16a34a",
    "paused": "#d97706",
    "stale": "#d97706",
    "completed": "#2563eb",
    "exited": "#dc2626",
    "stopped": "#dc2626",
    "idle": "#6b7280",
}


def _format_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "--"
    secs = max(0, int(seconds))
    mins, s = divmod(secs, 60)
    hrs, m = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def _fmt_float(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "--"
    try:
        return format(float(val), fmt)
    except (TypeError, ValueError):
        return "--"


def _middle_ellipsis(text: str, max_len: int = 38) -> str:
    """Shorten long filesystem paths by preserving drive/root and trailing segments."""
    if not text or len(text) <= max_len:
        return text
    norm = text.replace("/", "\\")
    parts = norm.split("\\")
    if len(parts) >= 3:
        head = parts[0] + "\\..."
        tail = "\\".join(parts[-2:])
        candidate = f"{head}\\{tail}"
        if len(candidate) <= max_len:
            return candidate
        tail = parts[-1]
        candidate = f"{head}\\{tail}"
        if len(candidate) <= max_len:
            return candidate
    keep_left = max(6, max_len // 3)
    keep_right = max(6, max_len - keep_left - 3)
    return f"{text[:keep_left]}...{text[-keep_right:]}"


def _resolve_default_checkpoint(exp_dir: Path) -> Path:
    """Standardized checkpoint lookup: best_model.pt -> best.pt -> newest .pt -> best_model.pt."""
    ckpt_dir = Path(exp_dir) / "checkpoints"
    for name in ("best_model.pt", "best.pt"):
        candidate = ckpt_dir / name
        if candidate.exists():
            return candidate
    if ckpt_dir.exists():
        pts = sorted(ckpt_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if pts:
            return pts[0]
    return ckpt_dir / "best_model.pt"


def _status_dot_color(display_text: str) -> str:
    low = display_text.lower()
    for key, color in STATUS_COLORS.items():
        if key in low:
            return color
    return STATUS_COLORS["idle"]


def _style_axis_frame(ax, border_color: str = BORDER_COLOR) -> None:
    """Keep subtle 1px border spines around image panels even with ticks hidden."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(border_color)
        spine.set_linewidth(1.0)


class _Tooltip:
    """Lightweight hover tooltip for displaying full paths or details."""

    def __init__(self, widget: tk.Widget, text_fn) -> None:
        self.widget = widget
        self.text_fn = text_fn
        self._tip: Optional[tk.Toplevel] = None
        widget.bind("<Enter>", self._show, add="+")
        widget.bind("<Leave>", self._hide, add="+")

    def _show(self, _event=None) -> None:
        text = self.text_fn()
        if not text:
            return
        self._hide()
        try:
            x = self.widget.winfo_rootx() + 12
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
            self._tip = tk.Toplevel(self.widget)
            self._tip.wm_overrideredirect(True)
            self._tip.wm_geometry(f"+{x}+{y}")
            lbl = tk.Label(
                self._tip,
                text=text,
                background="#1f2937",
                foreground="#f9fafb",
                font=("Consolas", 8),
                padx=6,
                pady=3,
                relief=tk.SOLID,
                borderwidth=1,
            )
            lbl.pack()
        except tk.TclError:
            self._tip = None

    def _hide(self, _event=None) -> None:
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None


class TrainingMonitorApp:
    """Independent native desktop GUI for monitoring, inspecting, and evaluating training."""

    POLL_INTERVAL_MS = 1500

    def __init__(self, root: tk.Tk, project_root: Path, initial_config: Optional[Path] = None) -> None:
        self.root = root
        self.project_root = Path(project_root)
        self.controller = TrainingController(self.project_root)

        self.root.title("GeoFoundry - Native AI Training Monitor")
        self.root.geometry("1320x860")
        self.root.minsize(1060, 720)
        self.root.configure(bg=BG_WINDOW)

        self._setup_styles()

        default_cfg = initial_config or (self.project_root / "configs" / "v2" / "D02.yaml")
        self.config_path_var = tk.StringVar(value=str(default_cfg))
        raw_cfg = load_config(default_cfg) if default_cfg.exists() else {}
        self.config: Dict[str, Any] = normalize_training_config(raw_cfg) if raw_cfg else {}

        default_exp = self.project_root / self.config.get("experiment", {}).get(
            "output_dir", "experiments/v2/D02/experiment_001"
        )
        self.exp_dir_var = tk.StringVar(value=str(default_exp))
        self.checkpoint_path_var = tk.StringVar(value=str(_resolve_default_checkpoint(default_exp)))
        self.init_from_var = tk.StringVar(value="")

        # Short display vars for middle-ellipsized path fields
        self.config_display_var = tk.StringVar()
        self.exp_display_var = tk.StringVar()
        self.init_display_var = tk.StringVar()
        self.ckpt_display_var = tk.StringVar()
        self.config_pill_var = tk.StringVar(value="--")

        # Training settings vars (owned exclusively by Training Settings tab)
        self.epochs_override_var = tk.StringVar()
        self.device_var = tk.StringVar()
        self.batch_size_var = tk.StringVar()
        self.lr_var = tk.StringVar()
        self.weight_decay_var = tk.StringVar()
        self.keep_best_k_var = tk.StringVar()
        self.base_channels_var = tk.StringVar()
        self.heatmap_sigma_var = tk.StringVar()
        self.conf_threshold_var = tk.StringVar()
        self.tolerance_px_var = tk.StringVar()
        self.min_peak_dist_var = tk.StringVar()
        self.deterministic_var = tk.BooleanVar(value=True)
        self.randomize_feed_var = tk.BooleanVar(value=False)
        self.use_packed_var = tk.BooleanVar(value=True)
        self.balanced_sampling_var = tk.BooleanVar(value=True)
        self.settings_dirty_var = tk.StringVar(value="Clean (matches config)")

        # Log pane controls
        self.log_autoscroll_var = tk.BooleanVar(value=True)
        self._last_log_text = ""

        # Sync defaults & bind live dirty/path listeners
        self._baseline_settings: Dict[str, Any] = {}
        self._suppress_dirty = False
        self._sync_settings_from_config()
        self._bind_var_listeners()
        self._refresh_path_displays()

        self.reader = ExperimentReader(Path(self.exp_dir_var.get()))
        self._last_metric_count = -1
        self._predictor_cache: Optional[GeometryPredictor] = None
        self._predictor_ckpt: Optional[Tuple[Any, ...]] = None

        self._pred_samples: List[Dict[str, Any]] = []
        self._pred_index = 0
        self._ds_entries: List[Dict[str, Any]] = []
        self._ds_index = 0

        self._build_ui()
        self.refresh_all()
        self._schedule_poll()

    # ---- Styling & helpers ----
    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("App.TFrame", background=BG_WINDOW)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure("Pill.TLabel", background=BG_PILL, foreground=TEXT_PRIMARY, font=("Segoe UI", 8, "bold"), padding=(8, 3))
        style.configure("Muted.TLabel", background=BG_CARD, foreground=TEXT_MUTED, font=("Segoe UI", 8))
        style.configure("CardTitle.TLabel", background=BG_CARD, foreground=TEXT_PRIMARY, font=("Segoe UI", 9, "bold"))
        style.configure("KpiLabel.TLabel", background=BG_CARD, foreground=TEXT_MUTED, font=("Segoe UI", 8))
        style.configure("KpiVal.TLabel", background=BG_CARD, foreground=TEXT_PRIMARY, font=("Consolas", 9, "bold"))
        style.configure("Card.TCheckbutton", background=BG_CARD, foreground=TEXT_PRIMARY, font=("Segoe UI", 9))
        style.configure("Card.TLabel", background=BG_CARD, foreground=TEXT_PRIMARY, font=("Segoe UI", 9))
        style.configure("Divider.TFrame", background=BORDER_COLOR)

        style.configure("TButton", padding=(8, 3), font=("Segoe UI", 9))
        style.configure("Small.TButton", padding=(6, 2), font=("Segoe UI", 8))
        style.configure(
            "Primary.TButton",
            background=ACCENT_BLUE,
            foreground="#ffffff",
            bordercolor=ACCENT_BLUE,
            padding=(12, 3),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "Primary.TButton",
            background=[("active", ACCENT_BLUE_HOVER), ("pressed", ACCENT_BLUE_HOVER)],
            foreground=[("active", "#ffffff")],
        )

        style.configure("TNotebook", background=BG_WINDOW, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(12, 6), font=("Segoe UI", 9))
        style.map("TNotebook.Tab", background=[("selected", BG_CARD)], foreground=[("selected", TEXT_PRIMARY)])

    def _make_card(self, parent: tk.Widget, padding: int = 10) -> tk.Frame:
        """Create a crisp white card with a 1px cool-gray border."""
        outer = tk.Frame(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            bd=0,
        )
        inner = ttk.Frame(outer, style="Card.TFrame", padding=padding)
        inner.pack(fill=tk.BOTH, expand=True)
        outer._inner = inner  # type: ignore[attr-defined]
        return outer

    def _bind_var_listeners(self) -> None:
        self.config_path_var.trace_add("write", lambda *_: self._refresh_path_displays())
        self.exp_dir_var.trace_add("write", lambda *_: self._refresh_path_displays())
        self.init_from_var.trace_add("write", lambda *_: self._refresh_path_displays())
        self.checkpoint_path_var.trace_add("write", lambda *_: self._refresh_path_displays())
        for var in self._settings_vars():
            var.trace_add("write", lambda *_: self._update_dirty_indicator())

    def _settings_vars(self) -> List[tk.Variable]:
        return [
            self.device_var,
            self.epochs_override_var,
            self.batch_size_var,
            self.lr_var,
            self.weight_decay_var,
            self.keep_best_k_var,
            self.base_channels_var,
            self.heatmap_sigma_var,
            self.conf_threshold_var,
            self.tolerance_px_var,
            self.min_peak_dist_var,
            self.deterministic_var,
            self.randomize_feed_var,
            self.use_packed_var,
            self.balanced_sampling_var,
        ]

    def _snapshot_settings(self) -> Dict[str, Any]:
        return {
            "device": self.device_var.get(),
            "epochs": self.epochs_override_var.get(),
            "batch_size": self.batch_size_var.get(),
            "lr": self.lr_var.get(),
            "weight_decay": self.weight_decay_var.get(),
            "keep_best_k": self.keep_best_k_var.get(),
            "base_channels": self.base_channels_var.get(),
            "heatmap_sigma": self.heatmap_sigma_var.get(),
            "conf_threshold": self.conf_threshold_var.get(),
            "tolerance_px": self.tolerance_px_var.get(),
            "min_peak_dist": self.min_peak_dist_var.get(),
            "deterministic": self.deterministic_var.get(),
            "randomize_feed": self.randomize_feed_var.get(),
            "use_packed": self.use_packed_var.get(),
            "balanced_sampling": self.balanced_sampling_var.get(),
        }

    def _update_dirty_indicator(self) -> None:
        if self._suppress_dirty:
            return
        dev = (self.device_var.get() or "auto").upper()
        ep = self.epochs_override_var.get().strip() or "?"
        self.config_pill_var.set(f"{dev} • {ep} ep")

        current = self._snapshot_settings()
        changed = [k for k, v in current.items() if self._baseline_settings.get(k) != v]
        if changed:
            self.settings_dirty_var.set(f"● Unsaved overrides ({len(changed)} modified)")
            if hasattr(self, "dirty_label"):
                self.dirty_label.configure(foreground="#b45309")
        else:
            self.settings_dirty_var.set("Clean (matches config defaults)")
            if hasattr(self, "dirty_label"):
                self.dirty_label.configure(foreground="#15803d")

    def _refresh_path_displays(self) -> None:
        self.config_display_var.set(_middle_ellipsis(self.config_path_var.get(), 32))
        self.exp_display_var.set(_middle_ellipsis(self.exp_dir_var.get(), 34))
        init_val = self.init_from_var.get().strip()
        self.init_display_var.set(_middle_ellipsis(init_val, 30) if init_val else "(none — train fresh)")
        self.ckpt_display_var.set(_middle_ellipsis(self.checkpoint_path_var.get(), 38))

    # ---- Layout construction ----
    def _build_ui(self) -> None:
        self._build_top_bar()
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

        self.tab_overview = ttk.Frame(self.notebook, style="App.TFrame")
        self.tab_inspector = ttk.Frame(self.notebook, style="App.TFrame")
        self.tab_inference = ttk.Frame(self.notebook, style="App.TFrame")
        self.tab_dataset = ttk.Frame(self.notebook, style="App.TFrame")
        self.tab_generator = ttk.Frame(self.notebook, style="App.TFrame")
        self.tab_settings = ttk.Frame(self.notebook, style="App.TFrame")

        self.notebook.add(self.tab_overview, text="  Overview & Live Graphs  ")
        self.notebook.add(self.tab_inspector, text="  Visual Prediction Inspector  ")
        self.notebook.add(self.tab_inference, text="  Inference (Draw / Upload)  ")
        self.notebook.add(self.tab_dataset, text="  Dataset Inspector  ")
        self.notebook.add(self.tab_generator, text="  Dataset Generator  ")
        self.notebook.add(self.tab_settings, text="  Training Settings  ")

        self._build_overview_tab()
        self._build_inspector_tab()
        self.inference_tab = InferenceTab(
            parent=self.tab_inference,
            project_root=self.project_root,
            checkpoint_path_var=self.checkpoint_path_var,
            ckpt_display_var=self.ckpt_display_var,
            make_card=self._make_card,
            on_load_checkpoint=self._on_load_checkpoint,
            attach_tooltip=lambda w, fn: _Tooltip(w, fn),
        )
        self._build_dataset_tab()
        self.generator_tab = DatasetGeneratorTab(
            parent=self.tab_generator,
            root=self.root,
            project_root=self.project_root,
            make_card=self._make_card,
            on_dataset_ready=self._on_dataset_generated,
        )
        self._build_settings_tab()

    def _on_dataset_generated(self) -> None:
        self._reload_dataset_split()
        self._reload_inspector_samples()

    def _build_top_bar(self) -> None:
        card = self._make_card(self.root, padding=10)
        card.pack(fill=tk.X, padx=12, pady=(12, 8))
        body = card._inner  # type: ignore[attr-defined]

        # Row 1: Context paths (evenly spaced with middle-ellipsis + hover tooltips)
        ctx = ttk.Frame(body, style="Card.TFrame")
        ctx.pack(fill=tk.X, pady=(0, 8))
        ctx.columnconfigure(1, weight=1)
        ctx.columnconfigure(4, weight=1)
        ctx.columnconfigure(7, weight=1)

        def _path_chip(col: int, label: str, disp_var: tk.StringVar, full_var: tk.StringVar, browse_cmd, clear_cmd=None) -> None:
            ttk.Label(ctx, text=label, style="CardTitle.TLabel").grid(row=0, column=col, sticky=tk.W, padx=(0 if col == 0 else 12, 4))
            chip = tk.Label(
                ctx,
                textvariable=disp_var,
                bg=BG_CONSOLE,
                fg=TEXT_PRIMARY,
                font=("Consolas", 8),
                anchor=tk.W,
                padx=6,
                pady=3,
                highlightbackground=BORDER_COLOR,
                highlightthickness=1,
            )
            chip.grid(row=0, column=col + 1, sticky=tk.EW, padx=(0, 4))
            _Tooltip(chip, full_var.get)
            btn_wrap = ttk.Frame(ctx, style="Card.TFrame")
            btn_wrap.grid(row=0, column=col + 2, sticky=tk.E)
            ttk.Button(btn_wrap, text="Browse", style="Small.TButton", command=browse_cmd).pack(side=tk.LEFT, padx=(0, 2))
            if clear_cmd is not None:
                ttk.Button(btn_wrap, text="Clear", style="Small.TButton", command=clear_cmd).pack(side=tk.LEFT)

        _path_chip(0, "Config", self.config_display_var, self.config_path_var, self._browse_config)
        _path_chip(3, "Experiment", self.exp_display_var, self.exp_dir_var, self._browse_experiment)
        _path_chip(
            6,
            "Init From",
            self.init_display_var,
            self.init_from_var,
            self._browse_init_from,
            clear_cmd=lambda: self.init_from_var.set(""),
        )

        # Thin horizontal separator between rows
        ttk.Frame(body, style="Divider.TFrame", height=1).pack(fill=tk.X, pady=(0, 8))

        # Row 2: Run controls (primary accent Start, Pause/Resume/Stop | Save/Load Ckpt | right-aligned Refresh)
        controls = ttk.Frame(body, style="Card.TFrame")
        controls.pack(fill=tk.X)

        ttk.Button(controls, text="Start Training", style="Primary.TButton", command=self._on_start).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(controls, text="Pause", command=lambda: self._on_cmd("pause")).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls, text="Resume", command=lambda: self._on_cmd("resume")).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls, text="Stop", command=lambda: self._on_cmd("stop")).pack(side=tk.LEFT, padx=(2, 8))

        tk.Frame(controls, bg=BORDER_COLOR, width=1, height=22).pack(side=tk.LEFT, padx=6)

        ttk.Button(controls, text="Save Ckpt", command=lambda: self._on_cmd("save_checkpoint")).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls, text="Load Ckpt", command=self._on_load_checkpoint).pack(side=tk.LEFT, padx=2)

        ttk.Button(controls, text="Refresh Metrics", command=self.refresh_all).pack(side=tk.RIGHT)

    def _build_overview_tab(self) -> None:
        self.overview_vars: Dict[str, tk.StringVar] = {}
        for key in (
            "status", "epoch", "step", "duration", "eta", "heartbeat",
            "lr", "train_loss", "val_loss", "best_val", "compute", "ram",
        ):
            self.overview_vars[key] = tk.StringVar(value="--")

        # 1. Compact KPI strip card
        kpi_card = self._make_card(self.tab_overview, padding=10)
        kpi_card.pack(fill=tk.X, padx=0, pady=(10, 8))
        kb = kpi_card._inner  # type: ignore[attr-defined]

        # Header row: status dot + status text + read-only config pill
        hdr = ttk.Frame(kb, style="Card.TFrame")
        hdr.pack(fill=tk.X, pady=(0, 8))

        self.status_dot_canvas = tk.Canvas(hdr, width=12, height=12, bg=BG_CARD, highlightthickness=0, bd=0)
        self.status_dot_canvas.pack(side=tk.LEFT, padx=(0, 6))
        self._status_dot_id = self.status_dot_canvas.create_oval(1, 1, 11, 11, fill=STATUS_COLORS["idle"], outline="")

        ttk.Label(hdr, textvariable=self.overview_vars["status"], style="CardTitle.TLabel").pack(side=tk.LEFT)
        ttk.Label(hdr, textvariable=self.config_pill_var, style="Pill.TLabel").pack(side=tk.RIGHT)
        ttk.Label(hdr, text="Heartbeat:", style="Muted.TLabel").pack(side=tk.RIGHT, padx=(10, 4))
        ttk.Label(hdr, textvariable=self.overview_vars["heartbeat"], style="KpiVal.TLabel").pack(side=tk.RIGHT, padx=(0, 12))

        ttk.Frame(kb, style="Divider.TFrame", height=1).pack(fill=tk.X, pady=(0, 8))

        # Horizontal KPI row with vertical dividers and monospace tabular figures
        kpi_row = ttk.Frame(kb, style="Card.TFrame")
        kpi_row.pack(fill=tk.X)

        kpi_specs = [
            ("Epoch", "epoch", 1),
            ("Step", "step", 1),
            ("Duration", "duration", 1),
            ("ETA", "eta", 1),
            ("LR", "lr", 1),
            ("Train Loss", "train_loss", 1),
            ("Val Loss", "val_loss", 1),
            ("Best Val", "best_val", 1),
            ("Compute", "compute", 2),
            ("Memory", "ram", 1),
        ]
        col = 0
        for idx, (label, key, weight) in enumerate(kpi_specs):
            if idx > 0:
                tk.Frame(kpi_row, bg=BORDER_COLOR, width=1).grid(row=0, column=col, sticky=tk.NS, padx=8)
                col += 1
            cell = ttk.Frame(kpi_row, style="Card.TFrame")
            cell.grid(row=0, column=col, sticky=tk.W)
            kpi_row.columnconfigure(col, weight=weight)
            ttk.Label(cell, text=label, style="KpiLabel.TLabel").pack(anchor=tk.W)
            ttk.Label(cell, textvariable=self.overview_vars[key], style="KpiVal.TLabel").pack(anchor=tk.W, pady=(1, 0))
            col += 1

        # 2. Live Graphs card (reclaims bottom toolbar space)
        graphs_card = self._make_card(self.tab_overview, padding=10)
        graphs_card.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        gb = graphs_card._inner  # type: ignore[attr-defined]

        g_hdr = ttk.Frame(gb, style="Card.TFrame")
        g_hdr.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(g_hdr, text="Live Training Graphs", style="CardTitle.TLabel").pack(side=tk.LEFT)
        ttk.Label(g_hdr, text="Use Zoom / Pan to inspect curves", style="Muted.TLabel").pack(side=tk.LEFT, padx=(8, 0))

        self.fig_metrics = Figure(figsize=(10, 4.4), dpi=100, facecolor=BG_CARD)
        self.ax_loss = self.fig_metrics.add_subplot(221)
        self.ax_lr = self.fig_metrics.add_subplot(222)
        self.ax_err = self.fig_metrics.add_subplot(223)
        self.ax_acc = self.fig_metrics.add_subplot(224)

        self.canvas_metrics = FigureCanvasTkAgg(self.fig_metrics, master=gb)
        # Instantiate toolbar hidden so we can reuse its exact pan/zoom/home/save handlers in compact header buttons
        self.toolbar_metrics = NavigationToolbar2Tk(self.canvas_metrics, gb, pack_toolbar=False)
        self.toolbar_metrics.update()

        ttk.Button(g_hdr, text="Save PNG", style="Small.TButton", command=self.toolbar_metrics.save_figure).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(g_hdr, text="Reset Zoom", style="Small.TButton", command=self.toolbar_metrics.home).pack(side=tk.RIGHT, padx=2)
        ttk.Button(g_hdr, text="Zoom Box", style="Small.TButton", command=self.toolbar_metrics.zoom).pack(side=tk.RIGHT, padx=2)
        ttk.Button(g_hdr, text="Pan", style="Small.TButton", command=self.toolbar_metrics.pan).pack(side=tk.RIGHT, padx=2)

        self.canvas_metrics.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 3. Tinted console log pane with Copy / Clear / Autoscroll
        log_card = self._make_card(self.tab_overview, padding=8)
        log_card.pack(fill=tk.X)
        lb = log_card._inner  # type: ignore[attr-defined]

        l_hdr = ttk.Frame(lb, style="Card.TFrame")
        l_hdr.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(l_hdr, text="Live Training / Launcher Log", style="CardTitle.TLabel").pack(side=tk.LEFT)
        ttk.Checkbutton(l_hdr, text="Autoscroll", style="Card.TCheckbutton", variable=self.log_autoscroll_var).pack(
            side=tk.RIGHT, padx=(6, 0)
        )
        ttk.Button(l_hdr, text="Clear", style="Small.TButton", command=self._clear_log_view).pack(side=tk.RIGHT, padx=2)
        ttk.Button(l_hdr, text="Copy", style="Small.TButton", command=self._copy_log_view).pack(side=tk.RIGHT, padx=2)

        log_wrap = tk.Frame(lb, bg=BG_CONSOLE, highlightbackground=BORDER_COLOR, highlightthickness=1)
        log_wrap.pack(fill=tk.X)
        y_scroll = ttk.Scrollbar(log_wrap, orient=tk.VERTICAL)
        self.log_text = tk.Text(
            log_wrap,
            height=5,
            wrap=tk.NONE,
            state=tk.DISABLED,
            font=("Consolas", 8),
            bg=BG_CONSOLE,
            fg=TEXT_PRIMARY,
            relief=tk.FLAT,
            borderwidth=0,
            padx=6,
            pady=4,
            yscrollcommand=y_scroll.set,
        )
        y_scroll.config(command=self.log_text.yview)
        y_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.pack(side=tk.LEFT, fill=tk.X, expand=True)

    def _build_inspector_tab(self) -> None:
        ctrl_card = self._make_card(self.tab_inspector, padding=10)
        ctrl_card.pack(fill=tk.X, pady=(10, 8))
        bar = ctrl_card._inner  # type: ignore[attr-defined]

        self.pred_split_var = tk.StringVar(value="validation")
        self.pred_filter_var = tk.StringVar(value="All")
        self.pred_sample_label = tk.StringVar(value="Sample 0 / 0")
        self.pred_detail_var = tk.StringVar(value="Load a checkpoint and select a sample to inspect predictions.")

        ttk.Label(bar, text="Split:", style="Card.TLabel").pack(side=tk.LEFT)
        split_cb = ttk.Combobox(
            bar, textvariable=self.pred_split_var, values=["validation", "testing"], width=11, state="readonly"
        )
        split_cb.pack(side=tk.LEFT, padx=(4, 10))
        split_cb.bind("<<ComboboxSelected>>", lambda _e: self._reload_inspector_samples())

        ttk.Label(bar, text="Filter:", style="Card.TLabel").pack(side=tk.LEFT)
        filt_cb = ttk.Combobox(
            bar, textvariable=self.pred_filter_var, values=["All", "Failed Only", "Passed Only"], width=11, state="readonly"
        )
        filt_cb.pack(side=tk.LEFT, padx=(4, 10))
        filt_cb.bind("<<ComboboxSelected>>", lambda _e: self._reload_inspector_samples())

        ttk.Button(bar, text="< Prev", style="Small.TButton", command=self._pred_prev).pack(side=tk.LEFT, padx=2)
        ttk.Label(bar, textvariable=self.pred_sample_label, style="Pill.TLabel", width=15, anchor=tk.CENTER).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="Next >", style="Small.TButton", command=self._pred_next).pack(side=tk.LEFT, padx=(2, 10))

        tk.Frame(bar, bg=BORDER_COLOR, width=1, height=22).pack(side=tk.LEFT, padx=6)

        ttk.Label(bar, text="Checkpoint:", style="CardTitle.TLabel").pack(side=tk.LEFT, padx=(4, 4))
        ckpt_chip = tk.Label(
            bar,
            textvariable=self.ckpt_display_var,
            bg=BG_CONSOLE,
            fg=TEXT_PRIMARY,
            font=("Consolas", 8),
            padx=6,
            pady=3,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            anchor=tk.W,
        )
        ckpt_chip.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        _Tooltip(ckpt_chip, self.checkpoint_path_var.get)

        ttk.Button(bar, text="Load Ckpt", style="Small.TButton", command=self._on_load_checkpoint).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Run Inspection", style="Primary.TButton", command=self._render_current_prediction).pack(
            side=tk.LEFT, padx=(4, 0)
        )

        # Compact metadata pill strip + empty-checkpoint recovery CTA
        meta_card = self._make_card(self.tab_inspector, padding=8)
        meta_card.pack(fill=tk.BOTH, expand=True)
        mb = meta_card._inner  # type: ignore[attr-defined]

        meta_bar = ttk.Frame(mb, style="Card.TFrame")
        meta_bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(meta_bar, textvariable=self.pred_detail_var, style="Pill.TLabel").pack(side=tk.LEFT)
        self.inspector_load_cta = ttk.Button(
            meta_bar,
            text="Load Checkpoint...",
            style="Small.TButton",
            command=self._on_load_checkpoint,
        )
        self.inspector_load_cta.pack(side=tk.RIGHT, padx=(6, 0))

        self.fig_pred = Figure(figsize=(11, 4.4), dpi=100, facecolor=BG_CARD)
        self.canvas_pred = FigureCanvasTkAgg(self.fig_pred, master=mb)
        self.toolbar_pred = NavigationToolbar2Tk(self.canvas_pred, mb, pack_toolbar=False)
        self.toolbar_pred.update()
        ttk.Button(meta_bar, text="Save PNG", style="Small.TButton", command=self.toolbar_pred.save_figure).pack(side=tk.RIGHT, padx=2)
        ttk.Button(meta_bar, text="Reset Zoom", style="Small.TButton", command=self.toolbar_pred.home).pack(side=tk.RIGHT, padx=2)
        ttk.Button(meta_bar, text="Zoom", style="Small.TButton", command=self.toolbar_pred.zoom).pack(side=tk.RIGHT, padx=2)

        self.canvas_pred.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _build_dataset_tab(self) -> None:
        ctrl_card = self._make_card(self.tab_dataset, padding=10)
        ctrl_card.pack(fill=tk.X, pady=(10, 8))
        bar = ctrl_card._inner  # type: ignore[attr-defined]

        self.ds_split_var = tk.StringVar(value="training")
        self.ds_sample_label = tk.StringVar(value="Sample 0 / 0")
        self.ds_aug_preview_var = tk.BooleanVar(value=False)
        self.ds_blur_var = tk.DoubleVar(value=1.0)
        self.ds_noise_var = tk.DoubleVar(value=12.0)
        self.ds_status_var = tk.StringVar(value="Select a split to inspect samples.")

        ttk.Label(bar, text="Split:", style="Card.TLabel").pack(side=tk.LEFT)
        ds_cb = ttk.Combobox(
            bar, textvariable=self.ds_split_var, values=["training", "validation", "testing"], width=11, state="readonly"
        )
        ds_cb.pack(side=tk.LEFT, padx=(4, 10))
        ds_cb.bind("<<ComboboxSelected>>", lambda _e: self._reload_dataset_split())

        ttk.Button(bar, text="< Prev", style="Small.TButton", command=self._ds_prev).pack(side=tk.LEFT, padx=2)
        ttk.Label(bar, textvariable=self.ds_sample_label, style="Pill.TLabel", width=15, anchor=tk.CENTER).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="Next >", style="Small.TButton", command=self._ds_next).pack(side=tk.LEFT, padx=(2, 10))

        tk.Frame(bar, bg=BORDER_COLOR, width=1, height=22).pack(side=tk.LEFT, padx=6)

        # Inline Augmentation group that dims/disables Blur & Noise when unchecked
        aug_box = tk.Frame(bar, bg=BG_CONSOLE, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=6, pady=2)
        aug_box.pack(side=tk.LEFT, padx=4)
        tk.Checkbutton(
            aug_box,
            text="Augmentation Preview",
            variable=self.ds_aug_preview_var,
            command=self._toggle_aug_controls,
            bg=BG_CONSOLE,
            activebackground=BG_CONSOLE,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))
        self.ds_blur_lbl = tk.Label(aug_box, text="Blur:", bg=BG_CONSOLE, fg=TEXT_MUTED, font=("Segoe UI", 8))
        self.ds_blur_lbl.pack(side=tk.LEFT)
        self.ds_blur_entry = ttk.Entry(aug_box, textvariable=self.ds_blur_var, width=5, state=tk.DISABLED)
        self.ds_blur_entry.pack(side=tk.LEFT, padx=(2, 8))
        self.ds_noise_lbl = tk.Label(aug_box, text="Noise:", bg=BG_CONSOLE, fg=TEXT_MUTED, font=("Segoe UI", 8))
        self.ds_noise_lbl.pack(side=tk.LEFT)
        self.ds_noise_entry = ttk.Entry(aug_box, textvariable=self.ds_noise_var, width=5, state=tk.DISABLED)
        self.ds_noise_entry.pack(side=tk.LEFT, padx=(2, 4))
        self.ds_apply_aug_btn = ttk.Button(
            aug_box, text="Apply", style="Small.TButton", command=self._render_dataset_sample, state=tk.DISABLED
        )
        self.ds_apply_aug_btn.pack(side=tk.LEFT, padx=(2, 0))

        ttk.Button(bar, text="Validate Split", command=self._validate_dataset_split).pack(side=tk.RIGHT)

        view_card = self._make_card(self.tab_dataset, padding=8)
        view_card.pack(fill=tk.BOTH, expand=True)
        vb = view_card._inner  # type: ignore[attr-defined]

        meta_bar = ttk.Frame(vb, style="Card.TFrame")
        meta_bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(meta_bar, textvariable=self.ds_status_var, style="Pill.TLabel").pack(side=tk.LEFT)

        self.fig_ds = Figure(figsize=(9, 4.4), dpi=100, facecolor=BG_CARD)
        self.canvas_ds = FigureCanvasTkAgg(self.fig_ds, master=vb)
        self.toolbar_ds = NavigationToolbar2Tk(self.canvas_ds, vb, pack_toolbar=False)
        self.toolbar_ds.update()
        ttk.Button(meta_bar, text="Save PNG", style="Small.TButton", command=self.toolbar_ds.save_figure).pack(side=tk.RIGHT, padx=(2, 0))
        ttk.Button(meta_bar, text="Reset Zoom", style="Small.TButton", command=self.toolbar_ds.home).pack(side=tk.RIGHT, padx=2)
        self.canvas_ds.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _build_settings_tab(self) -> None:
        outer_card = self._make_card(self.tab_settings, padding=14)
        outer_card.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        container = outer_card._inner  # type: ignore[attr-defined]
        container.columnconfigure(0, weight=1)
        container.columnconfigure(1, weight=1)

        # Left card: Training & Compute + Data & Sampling sub-header
        train_box = tk.Frame(container, bg=BG_CONSOLE, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=12, pady=10)
        train_box.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 8), pady=(0, 10))
        train_box.columnconfigure(1, weight=1)

        tk.Label(train_box, text="Training & Compute", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 9, "bold")).grid(
            row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 8)
        )

        tk.Label(train_box, text="Device (GPU / CPU):", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 9)).grid(
            row=1, column=0, sticky=tk.W, pady=4
        )
        ttk.Combobox(
            train_box, textvariable=self.device_var, values=["auto", "cuda", "cpu"], width=14, state="readonly"
        ).grid(row=1, column=1, sticky=tk.W, padx=(10, 0), pady=4)

        t_fields = [
            ("Epochs:", self.epochs_override_var),
            ("Batch Size:", self.batch_size_var),
            ("Learning Rate:", self.lr_var),
            ("Weight Decay:", self.weight_decay_var),
            ("Keep Best K Checkpoints:", self.keep_best_k_var),
        ]
        for idx, (label, var) in enumerate(t_fields, start=2):
            tk.Label(train_box, text=label, bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 9)).grid(
                row=idx, column=0, sticky=tk.W, pady=4
            )
            ttk.Entry(train_box, textvariable=var, width=16).grid(row=idx, column=1, sticky=tk.W, padx=(10, 0), pady=4)

        sep_row = len(t_fields) + 2
        tk.Frame(train_box, bg=BORDER_COLOR, height=1).grid(row=sep_row, column=0, columnspan=2, sticky=tk.EW, pady=(10, 8))
        tk.Label(train_box, text="Data & Sampling", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 9, "bold")).grid(
            row=sep_row + 1, column=0, columnspan=2, sticky=tk.W, pady=(0, 4)
        )

        chk_specs = [
            ("Deterministic Algorithms", self.deterministic_var),
            ("Randomize Feed (flips / rot90 / ink & noise jitter)", self.randomize_feed_var),
            ("Use Packed Dataset (packed.pt) when available", self.use_packed_var),
            ("Balanced Multi-Dataset Sampling (for ALL.yaml)", self.balanced_sampling_var),
        ]
        for idx, (text, var) in enumerate(chk_specs, start=sep_row + 2):
            tk.Checkbutton(
                train_box,
                text=text,
                variable=var,
                bg=BG_CONSOLE,
                activebackground=BG_CONSOLE,
                fg=TEXT_PRIMARY,
                font=("Segoe UI", 9),
            ).grid(row=idx, column=0, columnspan=2, sticky=tk.W, pady=2)

        # Right card: Model & Evaluation
        model_box = tk.Frame(container, bg=BG_CONSOLE, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=12, pady=10)
        model_box.grid(row=0, column=1, sticky=tk.NSEW, padx=(8, 0), pady=(0, 10))
        model_box.columnconfigure(1, weight=1)

        tk.Label(model_box, text="Model & Evaluation", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 9, "bold")).grid(
            row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 8)
        )

        m_fields = [
            ("Base Channels (CNN width):", self.base_channels_var),
            ("Heatmap Sigma (px):", self.heatmap_sigma_var),
            ("Confidence Threshold:", self.conf_threshold_var),
            ("Localization Tolerance (px):", self.tolerance_px_var),
            ("Min Peak Distance (NMS px):", self.min_peak_dist_var),
        ]
        for idx, (label, var) in enumerate(m_fields, start=1):
            tk.Label(model_box, text=label, bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 9)).grid(
                row=idx, column=0, sticky=tk.W, pady=4
            )
            ttk.Entry(model_box, textvariable=var, width=16).grid(row=idx, column=1, sticky=tk.W, padx=(10, 0), pady=4)

        tk.Frame(model_box, bg=BORDER_COLOR, height=1).grid(row=len(m_fields) + 1, column=0, columnspan=2, sticky=tk.EW, pady=(12, 8))
        tk.Label(
            model_box,
            text="'auto' uses your CUDA GPU when available, else CPU.\n"
                 "Overrides apply on Start Training or Resume without\n"
                 "modifying your original YAML config file.",
            bg=BG_CONSOLE,
            fg=TEXT_MUTED,
            justify=tk.LEFT,
            font=("Segoe UI", 8),
        ).grid(row=len(m_fields) + 2, column=0, columnspan=2, sticky=tk.W)

        # Pinned footer bar: Dirty indicator + Reset to Config Defaults
        footer = ttk.Frame(container, style="Card.TFrame")
        footer.grid(row=1, column=0, columnspan=2, sticky=tk.EW, pady=(4, 0))
        ttk.Frame(container, style="Divider.TFrame", height=1).grid(row=1, column=0, columnspan=2, sticky="ewn", pady=(0, 0))
        footer_inner = ttk.Frame(container, style="Card.TFrame", padding=(0, 8, 0, 0))
        footer_inner.grid(row=2, column=0, columnspan=2, sticky=tk.EW)

        self.dirty_label = tk.Label(
            footer_inner,
            textvariable=self.settings_dirty_var,
            bg=BG_CARD,
            fg="#15803d",
            font=("Segoe UI", 9, "bold"),
        )
        self.dirty_label.pack(side=tk.LEFT)
        ttk.Button(footer_inner, text="Reset to Config Defaults", command=self._sync_settings_from_config).pack(side=tk.RIGHT)

    def _toggle_aug_controls(self) -> None:
        enabled = bool(self.ds_aug_preview_var.get())
        state = tk.NORMAL if enabled else tk.DISABLED
        fg = TEXT_PRIMARY if enabled else TEXT_MUTED
        self.ds_blur_entry.configure(state=state)
        self.ds_noise_entry.configure(state=state)
        self.ds_apply_aug_btn.configure(state=state)
        self.ds_blur_lbl.configure(fg=fg)
        self.ds_noise_lbl.configure(fg=fg)
        self._render_dataset_sample()

    def _copy_log_view(self) -> None:
        try:
            text = self.log_text.get("1.0", tk.END).strip()
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
        except tk.TclError:
            pass

    def _clear_log_view(self) -> None:
        self._last_log_text = ""
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _sync_settings_from_config(self) -> None:
        self._suppress_dirty = True
        try:
            tr = self.config.get("training", {})
            md = self.config.get("model", {})
            ev = self.config.get("evaluation", {})
            self.device_var.set(str(tr.get("device", "auto")))
            self.epochs_override_var.set(str(tr.get("epochs", 20)))
            self.batch_size_var.set(str(tr.get("batch_size", 32)))
            self.lr_var.set(str(tr.get("learning_rate", 0.001)))
            self.weight_decay_var.set(str(tr.get("weight_decay", 0.0001)))
            self.keep_best_k_var.set(str(tr.get("keep_best_k", 3)))
            self.base_channels_var.set(str(md.get("base_channels", 16)))
            self.heatmap_sigma_var.set(str(md.get("heatmap_sigma", 2.5)))
            self.conf_threshold_var.set(str(ev.get("confidence_threshold", 0.35)))
            self.tolerance_px_var.set(str(ev.get("tolerance_px", 2.0)))
            self.min_peak_dist_var.set(str(ev.get("min_peak_distance", 5)))
            self.deterministic_var.set(bool(tr.get("deterministic", True)))
            self.randomize_feed_var.set(bool(tr.get("randomize_feed", False)))
            self.use_packed_var.set(bool(tr.get("use_packed", True)))
            self.balanced_sampling_var.set(bool(tr.get("balanced_sampling", True)))
            self._baseline_settings = self._snapshot_settings()
        finally:
            self._suppress_dirty = False
        self._update_dirty_indicator()

    def _collect_training_cli_args(self) -> List[str]:
        args: List[str] = ["--device", self.device_var.get().strip() or "auto"]
        batch_size = int(self.batch_size_var.get().strip())
        lr = float(self.lr_var.get().strip())
        wd = float(self.weight_decay_var.get().strip())
        keep_k = int(self.keep_best_k_var.get().strip())
        base_ch = int(self.base_channels_var.get().strip())
        sigma = float(self.heatmap_sigma_var.get().strip())
        conf = float(self.conf_threshold_var.get().strip())
        tol = float(self.tolerance_px_var.get().strip())
        min_pk = int(self.min_peak_dist_var.get().strip())
        if batch_size < 1 or keep_k < 1 or base_ch < 1 or min_pk < 1:
            raise ValueError("Batch size, keep-best-k, base channels, and min peak distance must be >= 1.")
        if lr <= 0 or sigma <= 0 or tol <= 0:
            raise ValueError("Learning rate, heatmap sigma, and tolerance must be > 0.")
        args.extend(
            [
                "--batch-size", str(batch_size),
                "--lr", str(lr),
                "--weight-decay", str(wd),
                "--keep-best-k", str(keep_k),
                "--base-channels", str(base_ch),
                "--heatmap-sigma", str(sigma),
                "--conf-threshold", str(conf),
                "--tolerance-px", str(tol),
                "--min-peak-distance", str(min_pk),
                "--deterministic", "true" if self.deterministic_var.get() else "false",
                "--randomize-feed", "true" if self.randomize_feed_var.get() else "false",
                "--use-packed", "true" if self.use_packed_var.get() else "false",
                "--balanced-sampling", "true" if self.balanced_sampling_var.get() else "false",
            ]
        )
        return args

    # ---- Actions & Controls ----
    def _browse_config(self) -> None:
        path = filedialog.askopenfilename(
            initialdir=str(self.project_root / "configs"),
            filetypes=[("YAML Config", "*.yaml *.yml")],
        )
        if path:
            self.config_path_var.set(path)
            self.config = normalize_training_config(load_config(path))
            self._sync_settings_from_config()
            exp_out = self.project_root / self.config.get("experiment", {}).get(
                "output_dir", "experiments/v2/D02/experiment_001"
            )
            self.exp_dir_var.set(str(exp_out))
            self.checkpoint_path_var.set(str(_resolve_default_checkpoint(exp_out)))
            self.reader = ExperimentReader(exp_out)
            self._last_metric_count = -1
            self.refresh_all()

    def _browse_experiment(self) -> None:
        path = filedialog.askdirectory(initialdir=str(self.project_root / "experiments"))
        if path:
            self.exp_dir_var.set(path)
            self.reader = ExperimentReader(Path(path))
            self.checkpoint_path_var.set(str(_resolve_default_checkpoint(Path(path))))
            self._last_metric_count = -1
            self.refresh_all()

    def _browse_init_from(self) -> None:
        path = filedialog.askopenfilename(
            initialdir=str(self.project_root / "experiments"),
            filetypes=[("PyTorch Checkpoint", "*.pt")],
        )
        if path:
            self.init_from_var.set(path)

    def _parse_epochs_override(self) -> Optional[int]:
        raw = self.epochs_override_var.get().strip()
        if not raw:
            return None
        val = int(raw)
        if val < 1:
            raise ValueError("Epochs must be >= 1")
        return val

    def _on_start(self) -> None:
        cfg_path = Path(self.config_path_var.get())
        if not cfg_path.exists():
            messagebox.showerror("Config Not Found", f"Missing config: {cfg_path}")
            return
        self.config = normalize_training_config(load_config(cfg_path))
        ds_roots = self.config.get("dataset", {}).get("dataset_roots")
        if ds_roots:
            found_any = any(
                (self.project_root / r / "training" / "manifest.json").exists()
                or (self.project_root / r / "training" / "packed.pt").exists()
                for r in ds_roots
            )
            if not found_any:
                messagebox.showerror(
                    "Dataset Not Found",
                    "No valid training splits found in dataset_roots.\n\nRun generate_dataset options in run_monitor.bat first.",
                )
                return
        else:
            ds_root = self._get_dataset_root()
            if (
                not (ds_root / "training" / "manifest.json").exists()
                and not (ds_root / "training" / "packed.pt").exists()
            ):
                messagebox.showerror(
                    "Dataset Not Found",
                    f"Training dataset missing at:\n{ds_root / 'training'}\n\nRun generate_dataset in run_monitor.bat first.",
                )
                return

        try:
            epochs_override = self._parse_epochs_override()
            extra_args = self._collect_training_cli_args()
        except ValueError as exc:
            messagebox.showerror("Invalid Settings", str(exc))
            return

        init_raw = self.init_from_var.get().strip()
        init_path: Optional[Path] = Path(init_raw) if init_raw else None
        if init_path is not None and not init_path.exists():
            messagebox.showerror("Init Checkpoint Not Found", f"Missing checkpoint:\n{init_path}")
            return

        exp_dir = self.project_root / self.config["experiment"]["output_dir"]
        self.exp_dir_var.set(str(exp_dir))
        self.reader = ExperimentReader(exp_dir)
        try:
            proc = self.controller.start_training(
                cfg_path,
                exp_dir=exp_dir,
                resume=False,
                epochs=epochs_override,
                init_from=init_path,
                extra_args=extra_args,
            )
            mode = "TRANSFERRING" if init_path is not None else "STARTING"
            self.overview_vars["status"].set(f"{mode} (PID {proc.pid})")
            self._last_metric_count = -1
            self.refresh_overview_and_graphs()
        except Exception as exc:
            messagebox.showerror("Launch Failed", str(exc))

    def _on_cmd(self, command: str) -> None:
        exp_dir = Path(self.exp_dir_var.get())
        if command == "resume":
            status = self.reader.read_status()
            alive = bool(status.get("process_alive", False))
            raw_status = str(status.get("status", "idle")).lower()
            if alive and raw_status == "paused":
                self.controller.send_command(exp_dir, "resume")
                return
            if not alive:
                resume_ckpt = self.reader.find_resume_checkpoint()
                if resume_ckpt is None:
                    messagebox.showwarning(
                        "No Checkpoint to Resume",
                        f"No last_checkpoint.pt (or last.pt) found in:\n{exp_dir / 'checkpoints'}\n\n"
                        "Click 'Start Training' to begin a new run.",
                    )
                    return
                cfg_path = Path(self.config_path_var.get())
                if not cfg_path.exists():
                    messagebox.showerror("Config Not Found", f"Missing config: {cfg_path}")
                    return
                try:
                    epochs_override = self._parse_epochs_override()
                    extra_args = self._collect_training_cli_args()
                    proc = self.controller.start_training(
                        cfg_path,
                        exp_dir=exp_dir,
                        resume=True,
                        epochs=epochs_override,
                        extra_args=extra_args,
                    )
                    self.overview_vars["status"].set(f"RESUMING (PID {proc.pid})")
                    self.refresh_overview_and_graphs()
                except Exception as exc:
                    messagebox.showerror("Resume Failed", str(exc))
                return
        self.controller.send_command(exp_dir, command)

    def _on_load_checkpoint(self) -> None:
        start_dir = Path(self.exp_dir_var.get()) / "checkpoints"
        if not start_dir.exists():
            start_dir = self.project_root / "experiments"
        path = filedialog.askopenfilename(
            initialdir=str(start_dir),
            filetypes=[("PyTorch Checkpoint", "*.pt")],
        )
        if path:
            self.checkpoint_path_var.set(path)
            self._predictor_cache = None
            self._render_current_prediction()

    # ---- Polling & Updates ----
    def _schedule_poll(self) -> None:
        self.root.after(self.POLL_INTERVAL_MS, self._poll_loop)

    def _poll_loop(self) -> None:
        try:
            self.refresh_overview_and_graphs()
        except Exception:
            pass
        self._schedule_poll()

    def refresh_all(self) -> None:
        self._last_metric_count = -1
        # Re-sync checkpoint lookup if current path doesn't exist
        if not Path(self.checkpoint_path_var.get()).exists():
            resolved = _resolve_default_checkpoint(Path(self.exp_dir_var.get()))
            self.checkpoint_path_var.set(str(resolved))
        self.refresh_overview_and_graphs()
        self._reload_inspector_samples()
        self._reload_dataset_split()

    def refresh_overview_and_graphs(self) -> None:
        status = self.reader.read_status()
        sys_stats = get_system_stats()

        display_status = str(status.get("display_status", status.get("status", "idle")))
        self.overview_vars["status"].set(display_status)
        if hasattr(self, "status_dot_canvas"):
            self.status_dot_canvas.itemconfig(self._status_dot_id, fill=_status_dot_color(display_status))

        self.overview_vars["epoch"].set(f"{status.get('epoch', 0)} / {status.get('total_epochs', 0)}")
        self.overview_vars["step"].set(f"{status.get('step', 0)} / {status.get('total_steps', 0)}")
        self.overview_vars["duration"].set(_format_duration(status.get("elapsed_sec")))
        self.overview_vars["eta"].set(_format_duration(status.get("eta_sec")))
        age = status.get("heartbeat_age_sec")
        self.overview_vars["heartbeat"].set(f"{_format_duration(age)} ago" if age is not None else "--")
        self.overview_vars["lr"].set(_fmt_float(status.get("learning_rate"), ".6f"))
        self.overview_vars["train_loss"].set(_fmt_float(status.get("train_loss"), ".6f"))
        self.overview_vars["val_loss"].set(_fmt_float(status.get("val_loss"), ".6f"))
        best_val = status.get("best_val_score")
        self.overview_vars["best_val"].set(f"{_fmt_float(best_val, '.4f')}" if best_val is not None else "--")
        self.overview_vars["compute"].set(sys_stats["compute"])
        self.overview_vars["ram"].set(sys_stats["ram"])

        log_tail = self.reader.read_recent_logs(max_lines=10)
        if log_tail != self._last_log_text:
            self._last_log_text = log_tail
            self.log_text.configure(state=tk.NORMAL)
            self.log_text.delete("1.0", tk.END)
            self.log_text.insert(tk.END, log_tail)
            if self.log_autoscroll_var.get():
                self.log_text.see(tk.END)
            self.log_text.configure(state=tk.DISABLED)

        rows = self.reader.read_metrics()
        if len(rows) != self._last_metric_count:
            self._last_metric_count = len(rows)
            self._redraw_metric_plots(rows)

    def _redraw_metric_plots(self, rows: List[Dict[str, float]]) -> None:
        for ax in (self.ax_loss, self.ax_lr, self.ax_err, self.ax_acc):
            ax.clear()
            ax.set_facecolor("#fafbfc")

        if rows:
            epochs = [r["epoch"] for r in rows]
            train_loss = [r.get("train_loss", np.nan) for r in rows]
            val_loss = [r.get("val_loss", np.nan) for r in rows]
            lrs = [r.get("learning_rate", np.nan) for r in rows]
            loc_err = [r.get("mean_localization_error_px", np.nan) for r in rows]
            prec = [r.get("precision", np.nan) for r in rows]
            rec = [r.get("recall", np.nan) for r in rows]
            pass_r = [r.get("pass_rate", np.nan) for r in rows]

            self.ax_loss.plot(epochs, train_loss, label="Train Loss", color="#2563eb", marker="o", markersize=3)
            self.ax_loss.plot(epochs, val_loss, label="Val Loss", color="#ea580c", marker="s", markersize=3)
            self.ax_loss.legend(fontsize=8, frameon=True, facecolor=BG_CARD, edgecolor=BORDER_COLOR)

            self.ax_lr.plot(epochs, lrs, color="#7c3aed", marker="o", markersize=3)

            self.ax_err.plot(epochs, loc_err, color="#dc2626", marker="o", markersize=3, label="Mean Error (px)")
            self.ax_err.axhline(2.0, color="#16a34a", linestyle="--", linewidth=1, label="Target (2.0 px)")
            self.ax_err.legend(fontsize=8, frameon=True, facecolor=BG_CARD, edgecolor=BORDER_COLOR)

            self.ax_acc.plot(epochs, prec, label="Precision", color="#2563eb", marker="o", markersize=3)
            self.ax_acc.plot(epochs, rec, label="Recall", color="#16a34a", marker="^", markersize=3)
            self.ax_acc.plot(epochs, pass_r, label="Pass Rate", color="#ea580c", linestyle="--", marker="s", markersize=3)
            self.ax_acc.set_ylim(-0.05, 1.05)
            self.ax_acc.legend(fontsize=8, frameon=True, facecolor=BG_CARD, edgecolor=BORDER_COLOR)

        self.ax_loss.set_title("Training vs Validation Loss", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
        self.ax_lr.set_title("Learning Rate Schedule", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
        self.ax_err.set_title("Localization Error (px)", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
        self.ax_acc.set_title("Precision / Recall / Pass Rate", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
        for ax in (self.ax_loss, self.ax_lr, self.ax_err, self.ax_acc):
            ax.set_xlabel("Epoch", fontsize=8, color=TEXT_MUTED)
            ax.tick_params(labelsize=8, colors=TEXT_MUTED)
            ax.grid(True, alpha=0.35, color="#cbd5e1")
            for spine in ax.spines.values():
                spine.set_color(BORDER_COLOR)

        self.fig_metrics.tight_layout(pad=1.6)
        self.canvas_metrics.draw_idle()

    # ---- Visual Prediction Inspector ----
    def _get_dataset_root(self) -> Path:
        if "collection" in self.config:
            col = self.config["collection"]
            return self.project_root / col["root_dir"] / str(col["config_id"])
        ds_rel = self.config.get("dataset", {}).get("root_dir", "datasets/generated/geofoundry_v2_001/D02")
        return self.project_root / ds_rel

    def _reload_inspector_samples(self) -> None:
        split = self.pred_split_var.get()
        split_dir = self._get_dataset_root() / split
        manifest_path = split_dir / "manifest.json"
        if not manifest_path.exists():
            self._pred_samples = []
            self.pred_sample_label.set("Sample 0 / 0")
            self.pred_detail_var.set(f"Dataset split not found: {_middle_ellipsis(str(split_dir), 48)}")
            self.fig_pred.clear()
            self.canvas_pred.draw_idle()
            return

        with manifest_path.open("r", encoding="utf-8") as f:
            entries = json.load(f).get("samples", [])

        val_records = {r["sample_id"]: r for r in self.reader.read_val_predictions()}
        filt = self.pred_filter_var.get()
        if filt == "Failed Only" and val_records:
            entries = [e for e in entries if val_records.get(e["sample_id"], {}).get("status") == "FAILED"]
        elif filt == "Passed Only" and val_records:
            entries = [e for e in entries if val_records.get(e["sample_id"], {}).get("status") == "PASSED"]

        self._pred_samples = entries
        self._pred_index = 0
        self._render_current_prediction()

    def _pred_prev(self) -> None:
        if self._pred_samples:
            self._pred_index = (self._pred_index - 1) % len(self._pred_samples)
            self._render_current_prediction()

    def _pred_next(self) -> None:
        if self._pred_samples:
            self._pred_index = (self._pred_index + 1) % len(self._pred_samples)
            self._render_current_prediction()

    def _get_predictor(self) -> Optional[GeometryPredictor]:
        ckpt = self.checkpoint_path_var.get()
        if not ckpt or not Path(ckpt).exists():
            return None
        ds_cfg = self.config.get("dataset", {})
        eval_cfg = self.config.get("evaluation", {})
        try:
            conf_thresh = float(self.conf_threshold_var.get())
        except (ValueError, AttributeError):
            conf_thresh = float(eval_cfg.get("confidence_threshold", 0.35))
        try:
            min_peak_dist = int(self.min_peak_dist_var.get())
        except (ValueError, AttributeError):
            min_peak_dist = int(eval_cfg.get("min_peak_distance", 5))

        geom_type = str(ds_cfg.get("geometry", {}).get("type", "point"))
        is_multi = geom_type != "point"
        cache_key = (ckpt, conf_thresh, min_peak_dist, is_multi)

        if self._predictor_cache is None or self._predictor_ckpt != cache_key:
            self._predictor_cache = GeometryPredictor(
                checkpoint_path=ckpt,
                device="cpu",
                confidence_threshold=conf_thresh,
                multi_point=None if is_multi else False,
                min_peak_distance=min_peak_dist,
            )
            if is_multi:
                self._predictor_cache.multi_point = True
            self._predictor_ckpt = cache_key
        return self._predictor_cache

    def _render_current_prediction(self) -> None:
        self.fig_pred.clear()
        if not self._pred_samples:
            self.pred_sample_label.set("Sample 0 / 0")
            self.canvas_pred.draw_idle()
            return

        self.pred_sample_label.set(f"Sample {self._pred_index + 1} / {len(self._pred_samples)}")
        entry = self._pred_samples[self._pred_index]
        split_dir = self._get_dataset_root() / self.pred_split_var.get()

        ann = load_annotation_unified(split_dir / entry["annotation"])
        img_meta = ann["image"]
        with Image.open(split_dir / entry["image"]) as img:
            raw_img = img.convert("RGB") if int(img_meta["channels"]) == 3 else img.convert("L")
            img_arr = np.asarray(raw_img)

        gt_pts = [Point2D(x=float(p["x"]), y=float(p["y"]), id=idx) for idx, p in enumerate(ann["geometry"]["points"])]
        gt_lines = ann["geometry"].get("lines", [])
        w, h = int(img_meta["width"]), int(img_meta["height"])
        diag = math.hypot(w, h)
        cmap = None if img_arr.ndim == 3 else "gray"

        predictor = self._get_predictor()
        axes = [self.fig_pred.add_subplot(1, 4, i + 1) for i in range(4)]

        axes[0].imshow(img_arr, cmap=cmap, vmin=0, vmax=255)
        axes[0].set_title("1. Original Input", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)

        axes[1].imshow(img_arr, cmap=cmap, vmin=0, vmax=255)
        for ln in gt_lines:
            axes[1].plot([ln["x1"], ln["x2"]], [ln["y1"], ln["y2"]], color="cyan", linestyle="--", linewidth=1.0)
        if gt_pts:
            axes[1].scatter([p.x for p in gt_pts], [p.y for p in gt_pts], c="lime", s=60, marker="+", linewidths=1.5)
        axes[1].set_title(f"2. Ground Truth ({len(gt_pts)} pts • {len(gt_lines)} ln)", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)

        if predictor is not None:
            res = predictor.predict(raw_img)
            heatmap = res["heatmap"]
            pred_pts = [Point2D(x=p["x"], y=p["y"], id=p["id"]) for p in res["points"]]
            try:
                tol = float(self.tolerance_px_var.get())
            except (ValueError, AttributeError):
                tol = float(self.config.get("evaluation", {}).get("tolerance_px", 2.0))

            matches, unmatched_gt, unmatched_pred = match_points_one_to_one(gt_pts, pred_pts, tolerance_px=tol)
            mean_err = float(np.mean([m[2] for m in matches])) if matches else 0.0
            err_norm = mean_err / diag
            top_conf = res["raw_peak"]["confidence"]
            pts_ok = (len(unmatched_gt) == 0 and len(unmatched_pred) == 0)

            has_line_head = "line_mask" in res
            line_iou: Optional[float] = None
            line_dice: Optional[float] = None
            line_ok = True
            if has_line_head:
                segs = [
                    LineSegment2D(x1=float(l["x1"]), y1=float(l["y1"]), x2=float(l["x2"]), y2=float(l["y2"]), id=str(l["id"]))
                    for l in gt_lines
                ]
                gt_line_mask = generate_line_mask_heatmap(segs, width=w, height=h, sigma=1.5)
                line_iou = compute_mask_iou(res["line_mask"], gt_line_mask, threshold=0.5)
                line_dice = compute_dice(res["line_mask"], gt_line_mask, threshold=0.5)
                line_ok = line_iou >= 0.7

            if gt_pts and gt_lines and has_line_head:
                status_text = "PASSED" if (pts_ok and line_ok) else "FAILED"
            elif gt_lines and has_line_head:
                status_text = f"PASSED • IoU={line_iou:.2f}" if line_ok else f"FAILED • IoU={line_iou:.2f}"
            elif pts_ok:
                status_text = "PASSED"
            else:
                status_text = f"FAILED • FN={len(unmatched_gt)} FP={len(unmatched_pred)}"

            if has_line_head and gt_lines and not gt_pts:
                axes[2].imshow(res["line_mask"], cmap="hot", vmin=0.0, vmax=1.0)
                axes[2].set_title(f"3. Pred Line Mask (max={float(res['line_mask'].max()):.2f})", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
            else:
                axes[2].imshow(heatmap, cmap="hot", vmin=0.0, vmax=1.0)
                axes[2].set_title(f"3. Point Heatmap (top={top_conf:.2f})", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)

            axes[3].imshow(img_arr, cmap=cmap, vmin=0, vmax=255)
            if has_line_head and (gt_lines or res.get("line_active_pixels", 0) > 0):
                axes[3].imshow(res["line_mask"], cmap="Reds", alpha=0.45, vmin=0.0, vmax=1.0)
            for ln in gt_lines:
                axes[3].plot([ln["x1"], ln["x2"]], [ln["y1"], ln["y2"]], color="cyan", linestyle="--", linewidth=0.9)
            if gt_pts:
                axes[3].scatter([p.x for p in gt_pts], [p.y for p in gt_pts], c="lime", s=60, marker="+", label="GT")
            if pred_pts:
                axes[3].scatter([p.x for p in pred_pts], [p.y for p in pred_pts], c="red", s=50, marker="x", label="Pred")
            ep_preds = res.get("endpoints", [])
            if ep_preds and gt_lines:
                axes[3].scatter([e["x"] for e in ep_preds], [e["y"] for e in ep_preds], c="orange", s=24, marker="D", label="EP")
            for gi, pi, _dist in matches:
                axes[3].plot([gt_pts[gi].x, pred_pts[pi].x], [gt_pts[gi].y, pred_pts[pi].y], color="yellow", linewidth=1.1)
            if gt_pts or pred_pts or (ep_preds and gt_lines):
                axes[3].legend(loc="upper right", fontsize=7)
            axes[3].set_title(f"4. Overlay ({status_text})", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)

            detail = (
                f"{entry['sample_id']}  •  {res.get('architecture', '?')}  •  "
                f"Pts {len(matches)}/{len(gt_pts)} (FP={len(unmatched_pred)}, FN={len(unmatched_gt)})  •  "
                f"Err {mean_err:.2f}px (norm {err_norm:.4f})"
            )
            if has_line_head and line_iou is not None and line_dice is not None:
                detail += f"  •  IoU {line_iou:.3f}  •  Dice {line_dice:.3f}  •  EP {len(ep_preds)}"
            self.pred_detail_var.set(detail)
        else:
            for ax, title, msg in (
                (axes[2], "3. Heatmap", "No checkpoint loaded.\nClick 'Load Checkpoint...' above."),
                (axes[3], "4. Overlay", "Train a model or load\ncheckpoints/best_model.pt."),
            ):
                ax.set_facecolor(BG_CONSOLE)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.text(0.5, 0.5, msg, ha="center", va="center", color=TEXT_MUTED, fontsize=9)
                ax.set_title(title, fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
            self.pred_detail_var.set(
                f"{entry['sample_id']}  •  No valid checkpoint at {_middle_ellipsis(self.checkpoint_path_var.get(), 42)}"
            )

        for ax in axes:
            _style_axis_frame(ax)

        self.fig_pred.tight_layout(pad=1.2)
        self.canvas_pred.draw_idle()

    # ---- Dataset Inspector ----
    def _reload_dataset_split(self) -> None:
        split_dir = self._get_dataset_root() / self.ds_split_var.get()
        manifest_path = split_dir / "manifest.json"
        if not manifest_path.exists():
            self._ds_entries = []
            self.ds_sample_label.set("Sample 0 / 0")
            self.ds_status_var.set(f"Dataset split not found: {_middle_ellipsis(str(split_dir), 48)}")
            self.fig_ds.clear()
            self.canvas_ds.draw_idle()
            return

        with manifest_path.open("r", encoding="utf-8") as f:
            self._ds_entries = json.load(f).get("samples", [])
        self._ds_index = 0
        self._render_dataset_sample()

    def _ds_prev(self) -> None:
        if self._ds_entries:
            self._ds_index = (self._ds_index - 1) % len(self._ds_entries)
            self._render_dataset_sample()

    def _ds_next(self) -> None:
        if self._ds_entries:
            self._ds_index = (self._ds_index + 1) % len(self._ds_entries)
            self._render_dataset_sample()

    def _validate_dataset_split(self) -> None:
        split_dir = self._get_dataset_root() / self.ds_split_var.get()
        try:
            manifest_path = split_dir / "manifest.json"
            with manifest_path.open("r", encoding="utf-8") as f:
                manifest = json.load(f)
            if str(manifest.get("schema_version", "1.0")) == "2.0":
                cfg_arg = self.config if "collection" in self.config else None
                report = validate_split_v2(split_dir, cfg=cfg_arg)
            else:
                report = validate_split_directory(split_dir, expected_count=1)
            self.ds_status_var.set(
                f"Validated  •  {report['valid_samples']:,} / {report['total_samples']:,} valid  •  "
                f"{report['failed_samples']} failed"
            )
        except Exception as exc:
            self.ds_status_var.set(f"Validation error: {exc}")

    def _render_dataset_sample(self) -> None:
        self.fig_ds.clear()
        if not self._ds_entries:
            self.ds_sample_label.set("Sample 0 / 0")
            self.canvas_ds.draw_idle()
            return

        self.ds_sample_label.set(f"Sample {self._ds_index + 1} / {len(self._ds_entries)}")
        entry = self._ds_entries[self._ds_index]
        split_dir = self._get_dataset_root() / self.ds_split_var.get()

        ann = load_annotation_unified(split_dir / entry["annotation"])
        img_meta = ann["image"]
        with Image.open(split_dir / entry["image"]) as img:
            raw_img = img.convert("RGB") if int(img_meta["channels"]) == 3 else img.convert("L")
            arr = np.asarray(raw_img)
        cmap = None if arr.ndim == 3 else "gray"

        pts = [Point2D(x=float(p["x"]), y=float(p["y"]), id=i) for i, p in enumerate(ann["geometry"]["points"])]
        lines = ann["geometry"].get("lines", [])
        in_bounds = points_within_bounds(pts, int(img_meta["width"]), int(img_meta["height"]))

        self.ds_status_var.set(
            f"{len(self._ds_entries):,} samples  •  {len(pts)} pts, {len(lines)} lines  •  "
            f"{img_meta['width']}×{img_meta['height']}  •  in_bounds={in_bounds}"
        )

        ax1 = self.fig_ds.add_subplot(1, 2, 1)
        ax1.imshow(arr, cmap=cmap, vmin=0, vmax=255)
        for ln in lines:
            ax1.plot([ln["x1"], ln["x2"]], [ln["y1"], ln["y2"]], color="cyan", linestyle="--", linewidth=1.0)
            ax1.scatter([ln["x1"], ln["x2"]], [ln["y1"], ln["y2"]], c="dodgerblue", s=16, marker="o")
        for pt in pts:
            ax1.scatter([pt.x], [pt.y], c="lime", s=70, marker="+", linewidths=1.5)
        ax1.set_title(f"Original + GT ({entry['sample_id']})", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
        _style_axis_frame(ax1)

        ax2 = self.fig_ds.add_subplot(1, 2, 2)
        if self.ds_aug_preview_var.get():
            try:
                blur_val = float(self.ds_blur_var.get())
                noise_val = float(self.ds_noise_var.get())
            except (tk.TclError, ValueError):
                blur_val, noise_val = 1.0, 12.0
            aug_img = apply_degradation_v2(
                raw_img,
                {"enabled": True, "blur_sigma": blur_val, "noise_std": noise_val},
                seed=int(ann.get("seed", 0)),
            )
            ax2.imshow(np.asarray(aug_img), cmap=cmap, vmin=0, vmax=255)
            ax2.set_title(f"Augmentation Preview (blur={blur_val:.1f}, noise={noise_val:.1f})", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
        else:
            ax2.imshow(arr, cmap=cmap, vmin=0, vmax=255)
            ax2.set_title("Augmentation Preview (Off)", fontsize=9, fontweight="bold", color=TEXT_MUTED)
        _style_axis_frame(ax2)

        self.fig_ds.tight_layout(pad=1.6)
        self.canvas_ds.draw_idle()


def launch_monitor(project_root: Path, config_path: Optional[Path] = None) -> None:
    """Create and run the native Tkinter desktop monitor window."""
    root = tk.Tk()
    TrainingMonitorApp(root, project_root=project_root, initial_config=config_path)
    root.mainloop()
