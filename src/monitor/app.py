"""Native Desktop AI Training Monitor using Tkinter and Matplotlib TkAgg."""

import json
import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

from src.data.augmentation import apply_augmentation
from src.data.validator import validate_split_directory
from src.geometry.point import Point2D, euclidean_distance, match_points_one_to_one, points_within_bounds
from src.inference.predictor import GeometryPredictor
from src.monitor.comm import ExperimentReader, TrainingController, get_system_stats
from src.utils.config import load_config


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


class TrainingMonitorApp:
    """Independent native desktop GUI for monitoring, inspecting, and evaluating training."""

    POLL_INTERVAL_MS = 1500

    def __init__(self, root: tk.Tk, project_root: Path, initial_config: Optional[Path] = None) -> None:
        self.root = root
        self.project_root = Path(project_root)
        self.controller = TrainingController(self.project_root)

        self.root.title("GeoFoundry - Native AI Training Monitor")
        self.root.geometry("1280x840")
        self.root.minsize(1024, 700)

        default_cfg = initial_config or (self.project_root / "configs" / "stage_01.yaml")
        self.config_path_var = tk.StringVar(value=str(default_cfg))
        self.config: Dict[str, Any] = load_config(default_cfg) if default_cfg.exists() else {}

        default_exp = self.project_root / self.config.get("experiment", {}).get(
            "output_dir", "experiments/stage_01/single_point/experiment_001"
        )
        self.exp_dir_var = tk.StringVar(value=str(default_exp))
        default_ckpt = default_exp / "checkpoints" / "best_model.pt"
        if not default_ckpt.exists():
            default_ckpt = default_exp / "checkpoints" / "best.pt"
        self.checkpoint_path_var = tk.StringVar(value=str(default_ckpt))

        self.reader = ExperimentReader(Path(self.exp_dir_var.get()))
        self._last_metric_count = -1
        self._predictor_cache: Optional[GeometryPredictor] = None
        self._predictor_ckpt: Optional[str] = None

        self._pred_samples: List[Dict[str, Any]] = []
        self._pred_index = 0
        self._ds_entries: List[Dict[str, Any]] = []
        self._ds_index = 0

        self._build_ui()
        self.refresh_all()
        self._schedule_poll()

    def _build_ui(self) -> None:
        self._build_top_bar()
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        self.tab_overview = ttk.Frame(self.notebook)
        self.tab_inspector = ttk.Frame(self.notebook)
        self.tab_dataset = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_overview, text="Overview & Live Graphs")
        self.notebook.add(self.tab_inspector, text="Visual Prediction Inspector")
        self.notebook.add(self.tab_dataset, text="Dataset Inspector")

        self._build_overview_tab()
        self._build_inspector_tab()
        self._build_dataset_tab()

    def _build_top_bar(self) -> None:
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill=tk.X)

        paths_frame = ttk.Frame(top)
        paths_frame.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(paths_frame, text="Config:").pack(side=tk.LEFT)
        ttk.Entry(paths_frame, textvariable=self.config_path_var, width=38).pack(side=tk.LEFT, padx=(4, 2))
        ttk.Button(paths_frame, text="Browse", command=self._browse_config).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(paths_frame, text="Experiment:").pack(side=tk.LEFT)
        ttk.Entry(paths_frame, textvariable=self.exp_dir_var, width=42).pack(side=tk.LEFT, padx=(4, 2))
        ttk.Button(paths_frame, text="Browse", command=self._browse_experiment).pack(side=tk.LEFT, padx=(0, 10))

        controls = ttk.Frame(top)
        controls.pack(fill=tk.X)

        ttk.Button(controls, text="Start Training", command=self._on_start).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls, text="Pause", command=lambda: self._on_cmd("pause")).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls, text="Resume", command=lambda: self._on_cmd("resume")).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls, text="Stop", command=lambda: self._on_cmd("stop")).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls, text="Save Checkpoint", command=lambda: self._on_cmd("save_checkpoint")).pack(
            side=tk.LEFT, padx=(10, 2)
        )
        ttk.Button(controls, text="Load Checkpoint", command=self._on_load_checkpoint).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls, text="Refresh Metrics", command=self.refresh_all).pack(side=tk.RIGHT, padx=2)

    def _build_overview_tab(self) -> None:
        overview = ttk.LabelFrame(self.tab_overview, text="Training Overview", padding=8)
        overview.pack(fill=tk.X, padx=8, pady=6)

        self.overview_vars: Dict[str, tk.StringVar] = {}
        fields = [
            ("Status", "status"),
            ("Epoch", "epoch"),
            ("Step", "step"),
            ("Duration", "duration"),
            ("ETA", "eta"),
            ("Learning Rate", "lr"),
            ("Train Loss", "train_loss"),
            ("Val Loss", "val_loss"),
            ("Best Val Error", "best_val"),
            ("Compute", "compute"),
            ("Memory", "ram"),
        ]
        for idx, (label, key) in enumerate(fields):
            r, c = divmod(idx, 6)
            var = tk.StringVar(value="--")
            self.overview_vars[key] = var
            ttk.Label(overview, text=f"{label}:", font=("Segoe UI", 9, "bold")).grid(
                row=r, column=c * 2, sticky=tk.W, padx=(6, 2), pady=2
            )
            ttk.Label(overview, textvariable=var, width=18).grid(
                row=r, column=c * 2 + 1, sticky=tk.W, padx=(0, 10), pady=2
            )

        graphs_frame = ttk.LabelFrame(self.tab_overview, text="Live Training Graphs (Zoom & Pan Enabled)", padding=4)
        graphs_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        self.fig_metrics = Figure(figsize=(10, 5.5), dpi=100)
        self.ax_loss = self.fig_metrics.add_subplot(221)
        self.ax_lr = self.fig_metrics.add_subplot(222)
        self.ax_err = self.fig_metrics.add_subplot(223)
        self.ax_acc = self.fig_metrics.add_subplot(224)

        self.canvas_metrics = FigureCanvasTkAgg(self.fig_metrics, master=graphs_frame)
        self.toolbar_metrics = NavigationToolbar2Tk(self.canvas_metrics, graphs_frame)
        self.toolbar_metrics.update()
        self.canvas_metrics.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _build_inspector_tab(self) -> None:
        bar = ttk.Frame(self.tab_inspector, padding=6)
        bar.pack(fill=tk.X)

        self.pred_split_var = tk.StringVar(value="validation")
        self.pred_filter_var = tk.StringVar(value="All")
        self.pred_sample_label = tk.StringVar(value="Sample 0 / 0")
        self.pred_detail_var = tk.StringVar(value="Load a checkpoint and select a sample to inspect predictions.")

        ttk.Label(bar, text="Split:").pack(side=tk.LEFT)
        split_cb = ttk.Combobox(
            bar, textvariable=self.pred_split_var, values=["validation", "testing"], width=12, state="readonly"
        )
        split_cb.pack(side=tk.LEFT, padx=(4, 10))
        split_cb.bind("<<ComboboxSelected>>", lambda _e: self._reload_inspector_samples())

        ttk.Label(bar, text="Filter:").pack(side=tk.LEFT)
        filt_cb = ttk.Combobox(
            bar, textvariable=self.pred_filter_var, values=["All", "Failed Only", "Passed Only"], width=12, state="readonly"
        )
        filt_cb.pack(side=tk.LEFT, padx=(4, 10))
        filt_cb.bind("<<ComboboxSelected>>", lambda _e: self._reload_inspector_samples())

        ttk.Button(bar, text="< Prev", command=self._pred_prev).pack(side=tk.LEFT, padx=2)
        ttk.Label(bar, textvariable=self.pred_sample_label, width=18, anchor=tk.CENTER).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="Next >", command=self._pred_next).pack(side=tk.LEFT, padx=2)

        ttk.Label(bar, text="Checkpoint:").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Entry(bar, textvariable=self.checkpoint_path_var, width=36).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Run Inspection", command=self._render_current_prediction).pack(side=tk.LEFT, padx=4)

        ttk.Label(self.tab_inspector, textvariable=self.pred_detail_var, padding=(8, 4)).pack(fill=tk.X)

        plot_frame = ttk.Frame(self.tab_inspector, padding=4)
        plot_frame.pack(fill=tk.BOTH, expand=True)

        self.fig_pred = Figure(figsize=(11, 4.2), dpi=100)
        self.canvas_pred = FigureCanvasTkAgg(self.fig_pred, master=plot_frame)
        self.toolbar_pred = NavigationToolbar2Tk(self.canvas_pred, plot_frame)
        self.toolbar_pred.update()
        self.canvas_pred.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _build_dataset_tab(self) -> None:
        bar = ttk.Frame(self.tab_dataset, padding=6)
        bar.pack(fill=tk.X)

        self.ds_split_var = tk.StringVar(value="training")
        self.ds_sample_label = tk.StringVar(value="Sample 0 / 0")
        self.ds_aug_preview_var = tk.BooleanVar(value=False)
        self.ds_blur_var = tk.DoubleVar(value=1.0)
        self.ds_noise_var = tk.DoubleVar(value=12.0)
        self.ds_status_var = tk.StringVar(value="Select a split to inspect samples or validate annotations.")

        ttk.Label(bar, text="Split:").pack(side=tk.LEFT)
        ds_cb = ttk.Combobox(
            bar, textvariable=self.ds_split_var, values=["training", "validation", "testing"], width=12, state="readonly"
        )
        ds_cb.pack(side=tk.LEFT, padx=(4, 10))
        ds_cb.bind("<<ComboboxSelected>>", lambda _e: self._reload_dataset_split())

        ttk.Button(bar, text="< Prev", command=self._ds_prev).pack(side=tk.LEFT, padx=2)
        ttk.Label(bar, textvariable=self.ds_sample_label, width=18, anchor=tk.CENTER).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="Next >", command=self._ds_next).pack(side=tk.LEFT, padx=2)

        ttk.Checkbutton(
            bar, text="Augmentation Preview", variable=self.ds_aug_preview_var, command=self._render_dataset_sample
        ).pack(side=tk.LEFT, padx=(12, 6))
        ttk.Label(bar, text="Blur:").pack(side=tk.LEFT)
        ttk.Entry(bar, textvariable=self.ds_blur_var, width=5).pack(side=tk.LEFT, padx=2)
        ttk.Label(bar, text="Noise:").pack(side=tk.LEFT)
        ttk.Entry(bar, textvariable=self.ds_noise_var, width=5).pack(side=tk.LEFT, padx=2)

        ttk.Button(bar, text="Validate Split", command=self._validate_dataset_split).pack(side=tk.RIGHT, padx=4)

        ttk.Label(self.tab_dataset, textvariable=self.ds_status_var, padding=(8, 4)).pack(fill=tk.X)

        ds_plot = ttk.Frame(self.tab_dataset, padding=4)
        ds_plot.pack(fill=tk.BOTH, expand=True)
        self.fig_ds = Figure(figsize=(9, 4.2), dpi=100)
        self.canvas_ds = FigureCanvasTkAgg(self.fig_ds, master=ds_plot)
        self.toolbar_ds = NavigationToolbar2Tk(self.canvas_ds, ds_plot)
        self.toolbar_ds.update()
        self.canvas_ds.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ---- Actions & Controls ----
    def _browse_config(self) -> None:
        path = filedialog.askopenfilename(
            initialdir=str(self.project_root / "configs"),
            filetypes=[("YAML Config", "*.yaml *.yml")],
        )
        if path:
            self.config_path_var.set(path)
            self.config = load_config(path)
            exp_out = self.project_root / self.config.get("experiment", {}).get(
                "output_dir", "experiments/stage_01/single_point/experiment_001"
            )
            self.exp_dir_var.set(str(exp_out))
            ckpt = exp_out / "checkpoints" / "best_model.pt"
            if not ckpt.exists():
                ckpt = exp_out / "checkpoints" / "best.pt"
            self.checkpoint_path_var.set(str(ckpt))
            self.reader = ExperimentReader(exp_out)
            self._last_metric_count = -1
            self.refresh_all()

    def _browse_experiment(self) -> None:
        path = filedialog.askdirectory(initialdir=str(self.project_root / "experiments"))
        if path:
            self.exp_dir_var.set(path)
            self.reader = ExperimentReader(Path(path))
            ckpts = self.reader.list_checkpoints()
            if ckpts:
                self.checkpoint_path_var.set(str(ckpts[0]))
            self._last_metric_count = -1
            self.refresh_all()

    def _on_start(self) -> None:
        cfg_path = Path(self.config_path_var.get())
        if not cfg_path.exists():
            messagebox.showerror("Config Not Found", f"Missing config: {cfg_path}")
            return
        self.config = load_config(cfg_path)
        exp_dir = self.project_root / self.config["experiment"]["output_dir"]
        self.exp_dir_var.set(str(exp_dir))
        self.reader = ExperimentReader(exp_dir)
        self.controller.start_training(cfg_path)
        self.overview_vars["status"].set("starting...")

    def _on_cmd(self, command: str) -> None:
        exp_dir = Path(self.exp_dir_var.get())
        if command == "resume":
            current_status = str(self.reader.read_status().get("status", "idle")).lower()
            last_ckpt = exp_dir / "checkpoints" / "last_checkpoint.pt"
            if current_status in ("stopped", "idle") and last_ckpt.exists():
                cfg_path = Path(self.config_path_var.get())
                if cfg_path.exists():
                    self.controller.start_training(cfg_path, resume=True)
                    self.overview_vars["status"].set("resuming...")
                    return
        self.controller.send_command(exp_dir, command)

    def _on_load_checkpoint(self) -> None:
        path = filedialog.askopenfilename(
            initialdir=str(Path(self.exp_dir_var.get()) / "checkpoints"),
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
        self.refresh_overview_and_graphs()
        self._reload_inspector_samples()
        self._reload_dataset_split()

    def refresh_overview_and_graphs(self) -> None:
        status = self.reader.read_status()
        sys_stats = get_system_stats()

        self.overview_vars["status"].set(str(status.get("status", "idle")).upper())
        self.overview_vars["epoch"].set(f"{status.get('epoch', 0)} / {status.get('total_epochs', 0)}")
        self.overview_vars["step"].set(f"{status.get('step', 0)} / {status.get('total_steps', 0)}")
        self.overview_vars["duration"].set(_format_duration(status.get("elapsed_sec")))
        self.overview_vars["eta"].set(_format_duration(status.get("eta_sec")))
        self.overview_vars["lr"].set(_fmt_float(status.get("learning_rate"), ".6f"))
        self.overview_vars["train_loss"].set(_fmt_float(status.get("train_loss"), ".6f"))
        self.overview_vars["val_loss"].set(_fmt_float(status.get("val_loss"), ".6f"))
        best_val = status.get("best_val_score")
        self.overview_vars["best_val"].set(f"{_fmt_float(best_val, '.3f')} px" if best_val is not None else "--")
        self.overview_vars["compute"].set(sys_stats["compute"])
        self.overview_vars["ram"].set(sys_stats["ram"])

        rows = self.reader.read_metrics()
        if len(rows) != self._last_metric_count:
            self._last_metric_count = len(rows)
            self._redraw_metric_plots(rows)

    def _redraw_metric_plots(self, rows: List[Dict[str, float]]) -> None:
        for ax in (self.ax_loss, self.ax_lr, self.ax_err, self.ax_acc):
            ax.clear()

        if rows:
            epochs = [r["epoch"] for r in rows]
            train_loss = [r.get("train_loss", np.nan) for r in rows]
            val_loss = [r.get("val_loss", np.nan) for r in rows]
            lrs = [r.get("learning_rate", np.nan) for r in rows]
            loc_err = [r.get("mean_localization_error_px", np.nan) for r in rows]
            prec = [r.get("precision", np.nan) for r in rows]
            rec = [r.get("recall", np.nan) for r in rows]
            pass_r = [r.get("pass_rate", np.nan) for r in rows]

            self.ax_loss.plot(epochs, train_loss, label="Train Loss", marker="o", markersize=3)
            self.ax_loss.plot(epochs, val_loss, label="Val Loss", marker="s", markersize=3)
            self.ax_loss.legend(fontsize=8)

            self.ax_lr.plot(epochs, lrs, color="tab:purple", marker="o", markersize=3)

            self.ax_err.plot(epochs, loc_err, color="tab:red", marker="o", markersize=3, label="Mean Error (px)")
            self.ax_err.axhline(2.0, color="green", linestyle="--", linewidth=1, label="Target (2.0 px)")
            self.ax_err.legend(fontsize=8)

            self.ax_acc.plot(epochs, prec, label="Precision", marker="o", markersize=3)
            self.ax_acc.plot(epochs, rec, label="Recall", marker="^", markersize=3)
            self.ax_acc.plot(epochs, pass_r, label="Pass Rate", linestyle="--", marker="s", markersize=3)
            self.ax_acc.set_ylim(-0.05, 1.05)
            self.ax_acc.legend(fontsize=8)

        self.ax_loss.set_title("Training vs Validation Loss", fontsize=10)
        self.ax_lr.set_title("Learning Rate Schedule", fontsize=10)
        self.ax_err.set_title("Localization Error (px)", fontsize=10)
        self.ax_acc.set_title("Precision / Recall / Pass Rate", fontsize=10)
        for ax in (self.ax_loss, self.ax_lr, self.ax_err, self.ax_acc):
            ax.set_xlabel("Epoch", fontsize=8)
            ax.grid(True, alpha=0.3)

        self.fig_metrics.tight_layout()
        self.canvas_metrics.draw_idle()

    # ---- Visual Prediction Inspector ----
    def _get_dataset_root(self) -> Path:
        ds_rel = self.config.get("dataset", {}).get("root_dir", "datasets/generated/stage_01")
        return self.project_root / ds_rel

    def _reload_inspector_samples(self) -> None:
        split = self.pred_split_var.get()
        split_dir = self._get_dataset_root() / split
        manifest_path = split_dir / "manifest.json"
        if not manifest_path.exists():
            self._pred_samples = []
            self.pred_sample_label.set("Sample 0 / 0")
            self.pred_detail_var.set(f"Dataset split not found: {split_dir}")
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
        if self._predictor_cache is None or self._predictor_ckpt != ckpt:
            model_cfg = self.config.get("model", {})
            ds_cfg = self.config.get("dataset", {})
            eval_cfg = self.config.get("evaluation", {})
            is_multi = str(ds_cfg.get("geometry", {}).get("type", "point")) == "point_collection"
            in_ch = int(model_cfg.get("in_channels", ds_cfg.get("resolution", {}).get("channels", 1)))
            self._predictor_cache = GeometryPredictor(
                checkpoint_path=ckpt,
                device="cpu",
                in_channels=in_ch,
                base_channels=int(model_cfg.get("base_channels", 16)),
                confidence_threshold=float(eval_cfg.get("confidence_threshold", 0.3)),
                multi_point=is_multi,
                min_peak_distance=int(eval_cfg.get("min_peak_distance", 5)),
            )
            self._predictor_ckpt = ckpt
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

        with Image.open(split_dir / entry["image"]) as img:
            raw_img = img.convert("RGB") if int(ann_channels := self.config.get("dataset", {}).get("resolution", {}).get("channels", 1)) == 3 else img.convert("L")
            img_arr = np.asarray(raw_img)
        with (split_dir / entry["annotation"]).open("r", encoding="utf-8") as f:
            ann = json.load(f)

        gt_pts = [Point2D(x=p["x"], y=p["y"], id=idx) for idx, p in enumerate(ann["geometry"]["points"])]
        w, h = int(ann["image_width"]), int(ann["image_height"])
        diag = math.hypot(w, h)
        cmap = None if img_arr.ndim == 3 else "gray"

        predictor = self._get_predictor()
        axes = [self.fig_pred.add_subplot(1, 4, i + 1) for i in range(4)]

        axes[0].imshow(img_arr, cmap=cmap, vmin=0, vmax=255)
        axes[0].set_title("1. Original Input", fontsize=9)

        axes[1].imshow(img_arr, cmap=cmap, vmin=0, vmax=255)
        axes[1].scatter([p.x for p in gt_pts], [p.y for p in gt_pts], c="lime", s=60, marker="+", linewidths=1.5)
        axes[1].set_title(f"2. Ground Truth ({len(gt_pts)} pts)", fontsize=9)

        if predictor is not None:
            res = predictor.predict(raw_img)
            heatmap = res["heatmap"]
            pred_pts = [Point2D(x=p["x"], y=p["y"], id=p["id"]) for p in res["points"]]
            tol = float(self.config.get("evaluation", {}).get("tolerance_px", 2.0))

            matches, unmatched_gt, unmatched_pred = match_points_one_to_one(gt_pts, pred_pts, tolerance_px=tol)
            mean_err = float(np.mean([m[2] for m in matches])) if matches else 0.0
            err_norm = mean_err / diag
            top_conf = res["raw_peak"]["confidence"]

            if len(unmatched_gt) == 0 and len(unmatched_pred) == 0:
                status_text = "PASSED"
            else:
                status_text = f"FAILED (FN={len(unmatched_gt)}, FP={len(unmatched_pred)})"

            axes[2].imshow(heatmap, cmap="hot", vmin=0.0, vmax=1.0)
            axes[2].set_title(f"3. Heatmap (top={top_conf:.2f})", fontsize=9)

            axes[3].imshow(img_arr, cmap=cmap, vmin=0, vmax=255)
            axes[3].scatter([p.x for p in gt_pts], [p.y for p in gt_pts], c="lime", s=60, marker="+", label="GT")
            if pred_pts:
                axes[3].scatter([p.x for p in pred_pts], [p.y for p in pred_pts], c="red", s=50, marker="x", label="Pred")
            for gi, pi, _dist in matches:
                axes[3].plot([gt_pts[gi].x, pred_pts[pi].x], [gt_pts[gi].y, pred_pts[pi].y], color="yellow", linewidth=1.1)
            axes[3].legend(loc="upper right", fontsize=7)
            axes[3].set_title(f"4. Overlay ({status_text})", fontsize=9)

            self.pred_detail_var.set(
                f"{entry['sample_id']} | GT={len(gt_pts)} Pred={len(pred_pts)} | "
                f"Matched={len(matches)} MeanErr={mean_err:.2f}px (norm={err_norm:.4f}) | "
                f"FP={len(unmatched_pred)} FN={len(unmatched_gt)}"
            )
        else:
            axes[2].text(0.5, 0.5, "No Checkpoint\nLoaded", ha="center", va="center")
            axes[2].set_title("3. Heatmap", fontsize=9)
            axes[3].text(0.5, 0.5, "Train or Load\nCheckpoint", ha="center", va="center")
            axes[3].set_title("4. Overlay", fontsize=9)
            self.pred_detail_var.set(f"{entry['sample_id']} | No valid checkpoint found at {self.checkpoint_path_var.get()}")

        for ax in axes:
            ax.axis("off")

        self.fig_pred.tight_layout()
        self.canvas_pred.draw_idle()

    # ---- Dataset Inspector ----
    def _reload_dataset_split(self) -> None:
        split_dir = self._get_dataset_root() / self.ds_split_var.get()
        manifest_path = split_dir / "manifest.json"
        if not manifest_path.exists():
            self._ds_entries = []
            self.ds_sample_label.set("Sample 0 / 0")
            self.ds_status_var.set(f"Dataset split not found: {split_dir}")
            self.fig_ds.clear()
            self.canvas_ds.draw_idle()
            return

        with manifest_path.open("r", encoding="utf-8") as f:
            self._ds_entries = json.load(f).get("samples", [])
        self._ds_index = 0
        self.ds_status_var.set(f"Loaded {len(self._ds_entries)} samples from {split_dir}")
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
            report = validate_split_directory(split_dir, expected_count=1)
            self.ds_status_var.set(
                f"Validation: {report['valid_samples']}/{report['total_samples']} valid | "
                f"Failed/Missing: {report['failed_samples']}"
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

        with Image.open(split_dir / entry["image"]) as img:
            raw_img = img.convert("L")
            arr = np.asarray(raw_img)
        with (split_dir / entry["annotation"]).open("r", encoding="utf-8") as f:
            ann = json.load(f)

        pts = [Point2D(x=p["x"], y=p["y"], id=p["id"]) for p in ann["geometry"]["points"]]
        in_bounds = points_within_bounds(pts, ann["image_width"], ann["image_height"])

        ax1 = self.fig_ds.add_subplot(1, 2, 1)
        ax1.imshow(arr, cmap="gray", vmin=0, vmax=255)
        for pt in pts:
            ax1.scatter([pt.x], [pt.y], c="lime", s=70, marker="+", linewidths=1.5)
        ax1.set_title(f"Original + Annotation (in_bounds={in_bounds})", fontsize=9)
        ax1.axis("off")

        ax2 = self.fig_ds.add_subplot(1, 2, 2)
        if self.ds_aug_preview_var.get():
            aug_img = apply_augmentation(
                raw_img,
                {"enabled": True, "blur_sigma": self.ds_blur_var.get(), "noise_std": self.ds_noise_var.get()},
                seed=int(ann.get("seed", 0)),
            )
            ax2.imshow(np.asarray(aug_img), cmap="gray", vmin=0, vmax=255)
            ax2.set_title(
                f"Augmentation Preview (blur={self.ds_blur_var.get():.1f}, noise={self.ds_noise_var.get():.1f})",
                fontsize=9,
            )
        else:
            ax2.imshow(arr, cmap="gray", vmin=0, vmax=255)
            ax2.set_title("Augmentation Preview (Disabled)", fontsize=9)
        ax2.axis("off")

        self.fig_ds.tight_layout()
        self.canvas_ds.draw_idle()


def launch_monitor(project_root: Path, config_path: Optional[Path] = None) -> None:
    """Create and run the native Tkinter desktop monitor window."""
    root = tk.Tk()
    TrainingMonitorApp(root, project_root=project_root, initial_config=config_path)
    root.mainloop()
