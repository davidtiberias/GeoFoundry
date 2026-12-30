"""Dataset Generator tab for the GeoFoundry Native Desktop Training Monitor."""

import copy
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Callable, Dict, List, Optional

import yaml

from src.monitor.comm import _resolve_python_exe
from src.utils.config import load_config


BG_CARD = "#ffffff"
BG_CONSOLE = "#f6f8fa"
BG_PILL = "#eef2f6"
BORDER_COLOR = "#d8dee6"
TEXT_PRIMARY = "#1f2937"
TEXT_MUTED = "#5b6472"

GEN_STATUS_COLORS = {
    "idle": "#6b7280",
    "generating": "#16a34a",
    "validating": "#2563eb",
    "packing": "#d97706",
    "done": "#2563eb",
    "stopped": "#dc2626",
    "error": "#dc2626",
}


class DatasetGeneratorTab:
    """Self-contained Dataset Generator tab with full v2 settings and live console output."""

    def __init__(
        self,
        parent: tk.Widget,
        root: tk.Tk,
        project_root: Path,
        make_card: Callable[..., tk.Frame],
        on_dataset_ready: Optional[Callable[[], None]] = None,
    ) -> None:
        self.parent = parent
        self.root = root
        self.project_root = Path(project_root)
        self._make_card = make_card
        self._on_dataset_ready = on_dataset_ready

        self._log_queue: "queue.Queue[str]" = queue.Queue()
        self._active_proc: Optional[subprocess.Popen] = None
        self._stop_requested = False
        self._worker_running = False
        self._poll_after_id: Optional[str] = None

        # Discover available D*.yaml configs
        self._config_ids = self._discover_v2_config_ids()

        # Settings variables
        self.mode_var = tk.StringVar(value="single")  # "single" | "all"
        self.config_id_var = tk.StringVar(value="D02" if "D02" in self._config_ids else (self._config_ids[0] if self._config_ids else "D01"))
        self.train_count_var = tk.StringVar(value="2800")
        self.val_count_var = tk.StringVar(value="600")
        self.test_count_var = tk.StringVar(value="600")
        self.limit_var = tk.StringVar(value="")
        self.seed_base_var = tk.StringVar(value="1200000")

        self.color_mode_var = tk.StringVar(value="black")
        self.opacity_min_var = tk.StringVar(value="1.0")
        self.opacity_max_var = tk.StringVar(value="1.0")
        self.antialias_var = tk.BooleanVar(value=True)
        self.supersampling_var = tk.StringVar(value="4")

        self.deg_enabled_var = tk.BooleanVar(value=False)
        self.blur_sigma_var = tk.StringVar(value="0.0")
        self.noise_std_var = tk.StringVar(value="0.0")
        self.jpeg_quality_var = tk.StringVar(value="")
        self.fade_factor_var = tk.StringVar(value="1.0")

        self.contact_sheet_var = tk.BooleanVar(value=True)
        self.auto_pack_var = tk.BooleanVar(value=True)
        self.force_repack_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="IDLE")
        self.autoscroll_var = tk.BooleanVar(value=True)

        self._build_ui()
        self.load_config_defaults()
        self._toggle_mode_controls()
        self._toggle_deg_controls()

    def _discover_v2_config_ids(self) -> List[str]:
        v2_dir = self.project_root / "configs" / "v2"
        if not v2_dir.exists():
            return ["D01", "D02"]
        ids = sorted(p.stem for p in v2_dir.glob("D*.yaml"))
        return ids or ["D01", "D02"]

    def _build_ui(self) -> None:
        container = ttk.Frame(self.parent, style="App.TFrame")
        container.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        container.columnconfigure(0, weight=5)
        container.columnconfigure(1, weight=6)
        container.rowconfigure(0, weight=1)

        # ---- Left Card: Settings ----
        left_card = self._make_card(container, padding=12)
        left_card.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 8))
        lb = left_card._inner  # type: ignore[attr-defined]
        lb.columnconfigure(1, weight=1)
        lb.columnconfigure(3, weight=1)

        ttk.Label(lb, text="Dataset Generator Settings (v2)", style="CardTitle.TLabel").grid(
            row=0, column=0, columnspan=4, sticky=tk.W, pady=(0, 8)
        )

        # Target mode
        mode_row = ttk.Frame(lb, style="Card.TFrame")
        mode_row.grid(row=1, column=0, columnspan=4, sticky=tk.EW, pady=(0, 8))
        tk.Radiobutton(
            mode_row,
            text="Single Config",
            variable=self.mode_var,
            value="single",
            command=self._toggle_mode_controls,
            bg=BG_CARD,
            activebackground=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)
        self.cfg_combo = ttk.Combobox(
            mode_row, textvariable=self.config_id_var, values=self._config_ids, width=8, state="readonly"
        )
        self.cfg_combo.pack(side=tk.LEFT, padx=(6, 16))
        self.cfg_combo.bind("<<ComboboxSelected>>", lambda _e: self.load_config_defaults())

        tk.Radiobutton(
            mode_row,
            text=f"ALL ({self._config_ids[0]}–{self._config_ids[-1]})",
            variable=self.mode_var,
            value="all",
            command=self._toggle_mode_controls,
            bg=BG_CARD,
            activebackground=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)

        # Section 1: Splits & Seed
        split_box = tk.Frame(lb, bg=BG_CONSOLE, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=10, pady=8)
        split_box.grid(row=2, column=0, columnspan=4, sticky=tk.EW, pady=(0, 8))
        tk.Label(split_box, text="Splits & Seed", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 8, "bold")).grid(
            row=0, column=0, columnspan=4, sticky=tk.W, pady=(0, 6)
        )
        self._single_widgets: List[tk.Widget] = []

        tk.Label(split_box, text="Training:", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 8)).grid(row=1, column=0, sticky=tk.W, pady=2)
        e_trn = ttk.Entry(split_box, textvariable=self.train_count_var, width=10)
        e_trn.grid(row=1, column=1, sticky=tk.W, padx=(4, 14), pady=2)

        tk.Label(split_box, text="Validation:", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 8)).grid(row=1, column=2, sticky=tk.W, pady=2)
        e_val = ttk.Entry(split_box, textvariable=self.val_count_var, width=10)
        e_val.grid(row=1, column=3, sticky=tk.W, padx=(4, 0), pady=2)

        tk.Label(split_box, text="Testing:", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 8)).grid(row=2, column=0, sticky=tk.W, pady=2)
        e_tst = ttk.Entry(split_box, textvariable=self.test_count_var, width=10)
        e_tst.grid(row=2, column=1, sticky=tk.W, padx=(4, 14), pady=2)

        tk.Label(split_box, text="Seed Base:", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 8)).grid(row=2, column=2, sticky=tk.W, pady=2)
        e_seed = ttk.Entry(split_box, textvariable=self.seed_base_var, width=10)
        e_seed.grid(row=2, column=3, sticky=tk.W, padx=(4, 0), pady=2)

        tk.Label(split_box, text="Limit / Split (optional cap):", bg=BG_CONSOLE, fg=TEXT_MUTED, font=("Segoe UI", 8)).grid(
            row=3, column=0, columnspan=2, sticky=tk.W, pady=(6, 0)
        )
        ttk.Entry(split_box, textvariable=self.limit_var, width=10).grid(row=3, column=2, sticky=tk.W, padx=(4, 0), pady=(6, 0))
        tk.Label(split_box, text="(blank = full)", bg=BG_CONSOLE, fg=TEXT_MUTED, font=("Segoe UI", 8)).grid(
            row=3, column=3, sticky=tk.W, pady=(6, 0)
        )
        self._single_widgets.extend([e_trn, e_val, e_tst, e_seed])

        # Section 2: Appearance & Rendering
        app_box = tk.Frame(lb, bg=BG_CONSOLE, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=10, pady=8)
        app_box.grid(row=3, column=0, columnspan=4, sticky=tk.EW, pady=(0, 8))
        tk.Label(app_box, text="Appearance & Rendering (Single Config overrides)", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 8, "bold")).grid(
            row=0, column=0, columnspan=4, sticky=tk.W, pady=(0, 6)
        )
        tk.Label(app_box, text="Color Mode:", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 8)).grid(row=1, column=0, sticky=tk.W, pady=2)
        c_mode = ttk.Combobox(app_box, textvariable=self.color_mode_var, values=["black", "grayscale", "palette", "rgb"], width=10, state="readonly")
        c_mode.grid(row=1, column=1, sticky=tk.W, padx=(4, 14), pady=2)

        tk.Label(app_box, text="Supersample:", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 8)).grid(row=1, column=2, sticky=tk.W, pady=2)
        e_ss = ttk.Entry(app_box, textvariable=self.supersampling_var, width=8)
        e_ss.grid(row=1, column=3, sticky=tk.W, padx=(4, 0), pady=2)

        tk.Label(app_box, text="Opacity Min:", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 8)).grid(row=2, column=0, sticky=tk.W, pady=2)
        e_op1 = ttk.Entry(app_box, textvariable=self.opacity_min_var, width=10)
        e_op1.grid(row=2, column=1, sticky=tk.W, padx=(4, 14), pady=2)

        tk.Label(app_box, text="Opacity Max:", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 8)).grid(row=2, column=2, sticky=tk.W, pady=2)
        e_op2 = ttk.Entry(app_box, textvariable=self.opacity_max_var, width=8)
        e_op2.grid(row=2, column=3, sticky=tk.W, padx=(4, 0), pady=2)

        cb_aa = tk.Checkbutton(
            app_box,
            text="Antialiasing enabled",
            variable=self.antialias_var,
            bg=BG_CONSOLE,
            activebackground=BG_CONSOLE,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 8),
        )
        cb_aa.grid(row=3, column=0, columnspan=4, sticky=tk.W, pady=(4, 0))
        self._single_widgets.extend([c_mode, e_ss, e_op1, e_op2, cb_aa])

        # Section 3: Degradation (dims when disabled)
        deg_box = tk.Frame(lb, bg=BG_CONSOLE, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=10, pady=8)
        deg_box.grid(row=4, column=0, columnspan=4, sticky=tk.EW, pady=(0, 8))
        self.cb_deg = tk.Checkbutton(
            deg_box,
            text="Enable Image Degradation (blur / noise / JPEG / fade)",
            variable=self.deg_enabled_var,
            command=self._toggle_deg_controls,
            bg=BG_CONSOLE,
            activebackground=BG_CONSOLE,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 8, "bold"),
        )
        self.cb_deg.grid(row=0, column=0, columnspan=4, sticky=tk.W, pady=(0, 6))
        self._deg_labels: List[tk.Label] = []
        self._deg_entries: List[ttk.Entry] = []

        for r, c, label, var in (
            (1, 0, "Blur σ:", self.blur_sigma_var),
            (1, 2, "Noise σ:", self.noise_std_var),
            (2, 0, "JPEG Q:", self.jpeg_quality_var),
            (2, 2, "Fade (0-1):", self.fade_factor_var),
        ):
            lbl = tk.Label(deg_box, text=label, bg=BG_CONSOLE, fg=TEXT_MUTED, font=("Segoe UI", 8))
            lbl.grid(row=r, column=c, sticky=tk.W, pady=2)
            ent = ttk.Entry(deg_box, textvariable=var, width=9)
            ent.grid(row=r, column=c + 1, sticky=tk.W, padx=(4, 14 if c == 0 else 0), pady=2)
            self._deg_labels.append(lbl)
            self._deg_entries.append(ent)
        self._single_widgets.append(self.cb_deg)

        # Section 4: Post-processing options
        opt_box = tk.Frame(lb, bg=BG_CONSOLE, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=10, pady=8)
        opt_box.grid(row=5, column=0, columnspan=4, sticky=tk.EW, pady=(0, 10))
        tk.Label(opt_box, text="Post-Processing", bg=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 8, "bold")).pack(anchor=tk.W, pady=(0, 4))
        for text, var in (
            ("Generate training contact sheet PNG", self.contact_sheet_var),
            ("Auto-pack splits into packed.pt for fast loading", self.auto_pack_var),
            ("Force overwrite existing packed.pt", self.force_repack_var),
        ):
            tk.Checkbutton(
                opt_box, text=text, variable=var, bg=BG_CONSOLE, activebackground=BG_CONSOLE, fg=TEXT_PRIMARY, font=("Segoe UI", 8)
            ).pack(anchor=tk.W, pady=1)

        footer = ttk.Frame(lb, style="Card.TFrame")
        footer.grid(row=6, column=0, columnspan=4, sticky=tk.EW)
        ttk.Button(footer, text="Reset to Config Defaults", style="Small.TButton", command=self.load_config_defaults).pack(side=tk.LEFT)
        ttk.Label(footer, text="Original YAML configs stay untouched", style="Muted.TLabel").pack(side=tk.RIGHT)

        # ---- Right Card: Actions & Live Output ----
        right_card = self._make_card(container, padding=12)
        right_card.grid(row=0, column=1, sticky=tk.NSEW)
        rb = right_card._inner  # type: ignore[attr-defined]

        hdr = ttk.Frame(rb, style="Card.TFrame")
        hdr.pack(fill=tk.X, pady=(0, 8))
        self._dot_canvas = tk.Canvas(hdr, width=12, height=12, bg=BG_CARD, highlightthickness=0, bd=0)
        self._dot_canvas.pack(side=tk.LEFT, padx=(0, 6))
        self._dot_id = self._dot_canvas.create_oval(1, 1, 11, 11, fill=GEN_STATUS_COLORS["idle"], outline="")
        ttk.Label(hdr, textvariable=self.status_var, style="CardTitle.TLabel").pack(side=tk.LEFT)
        ttk.Button(hdr, text="Open Output Folder", style="Small.TButton", command=self._open_output_folder).pack(side=tk.RIGHT)

        btn_row = ttk.Frame(rb, style="Card.TFrame")
        btn_row.pack(fill=tk.X, pady=(0, 10))
        self.btn_generate = ttk.Button(btn_row, text="Generate Dataset", style="Primary.TButton", command=lambda: self._start_task("generate"))
        self.btn_generate.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_validate = ttk.Button(btn_row, text="Validate Only", command=lambda: self._start_task("validate"))
        self.btn_validate.pack(side=tk.LEFT, padx=2)
        self.btn_pack = ttk.Button(btn_row, text="Pack to packed.pt", command=lambda: self._start_task("pack"))
        self.btn_pack.pack(side=tk.LEFT, padx=2)
        self.btn_stop = ttk.Button(btn_row, text="Stop", command=self._stop_task, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.RIGHT)

        ttk.Frame(rb, style="Divider.TFrame", height=1).pack(fill=tk.X, pady=(0, 8))

        log_hdr = ttk.Frame(rb, style="Card.TFrame")
        log_hdr.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(log_hdr, text="Generator Console Log", style="CardTitle.TLabel").pack(side=tk.LEFT)
        ttk.Checkbutton(log_hdr, text="Autoscroll", style="Card.TCheckbutton", variable=self.autoscroll_var).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(log_hdr, text="Clear", style="Small.TButton", command=self._clear_log).pack(side=tk.RIGHT, padx=2)
        ttk.Button(log_hdr, text="Copy", style="Small.TButton", command=self._copy_log).pack(side=tk.RIGHT, padx=2)

        log_wrap = tk.Frame(rb, bg=BG_CONSOLE, highlightbackground=BORDER_COLOR, highlightthickness=1)
        log_wrap.pack(fill=tk.BOTH, expand=True)
        ys = ttk.Scrollbar(log_wrap, orient=tk.VERTICAL)
        self.log_text = tk.Text(
            log_wrap,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("Consolas", 8),
            bg=BG_CONSOLE,
            fg=TEXT_PRIMARY,
            relief=tk.FLAT,
            borderwidth=0,
            padx=8,
            pady=6,
            yscrollcommand=ys.set,
        )
        ys.config(command=self.log_text.yview)
        ys.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # ---- Config Loading & Control State ----
    def _selected_config_path(self) -> Path:
        return self.project_root / "configs" / "v2" / f"{self.config_id_var.get()}.yaml"

    def load_config_defaults(self) -> None:
        cfg_path = self._selected_config_path()
        if not cfg_path.exists():
            return
        cfg = load_config(cfg_path)
        splits = cfg.get("splits", {})
        self.train_count_var.set(str(splits.get("training", {}).get("count", 2800)))
        self.val_count_var.set(str(splits.get("validation", {}).get("count", 600)))
        self.test_count_var.set(str(splits.get("testing", {}).get("count", 600)))
        self.seed_base_var.set(str(splits.get("training", {}).get("seed_base", 1200000)))

        rend = cfg.get("rendering", {})
        pt_app = rend.get("points_appearance", rend.get("lines_appearance", {}))
        self.color_mode_var.set(str(pt_app.get("color_mode", "black")))
        op = pt_app.get("opacity", {"min": 1.0, "max": 1.0})
        self.opacity_min_var.set(str(op.get("min", 1.0) if isinstance(op, dict) else op))
        self.opacity_max_var.set(str(op.get("max", 1.0) if isinstance(op, dict) else op))
        self.antialias_var.set(bool(rend.get("antialiasing", True)))
        self.supersampling_var.set(str(rend.get("supersampling", 4)))

        deg = cfg.get("degradation", {})
        self.deg_enabled_var.set(bool(deg.get("enabled", False)))
        self.blur_sigma_var.set(str(deg.get("blur_sigma", 0.0)))
        self.noise_std_var.set(str(deg.get("noise_std", 0.0)))
        jq = deg.get("jpeg_quality")
        self.jpeg_quality_var.set("" if jq is None else str(jq))
        self.fade_factor_var.set(str(deg.get("fade_factor", 1.0)))
        self._toggle_deg_controls()

    def _toggle_mode_controls(self) -> None:
        is_single = self.mode_var.get() == "single"
        self.cfg_combo.configure(state="readonly" if is_single else "disabled")
        for w in self._single_widgets:
            try:
                if isinstance(w, ttk.Combobox):
                    w.configure(state="readonly" if is_single else "disabled")
                else:
                    w.configure(state=tk.NORMAL if is_single else tk.DISABLED)
            except tk.TclError:
                pass
        self._toggle_deg_controls()

    def _toggle_deg_controls(self) -> None:
        enabled = self.mode_var.get() == "single" and bool(self.deg_enabled_var.get())
        state = tk.NORMAL if enabled else tk.DISABLED
        fg = TEXT_PRIMARY if enabled else TEXT_MUTED
        for lbl in self._deg_labels:
            lbl.configure(fg=fg)
        for ent in self._deg_entries:
            ent.configure(state=state)

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)
        low = text.lower()
        color = GEN_STATUS_COLORS["idle"]
        for key, col in GEN_STATUS_COLORS.items():
            if key in low:
                color = col
                break
        self._dot_canvas.itemconfig(self._dot_id, fill=color)

    def _append_log(self, line: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, line + "\n")
        if self.autoscroll_var.get():
            self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _clear_log(self) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _copy_log(self) -> None:
        try:
            text = self.log_text.get("1.0", tk.END).strip()
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
        except tk.TclError:
            pass

    def _open_output_folder(self) -> None:
        base = self.project_root / "datasets" / "generated" / "geofoundry_v2_001"
        target = (base / self.config_id_var.get()) if self.mode_var.get() == "single" else base
        target.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(target)])

    def _build_override_config(self) -> Dict[str, Any]:
        cfg = copy.deepcopy(load_config(self._selected_config_path()))
        trn_n = int(self.train_count_var.get().strip())
        val_n = int(self.val_count_var.get().strip())
        tst_n = int(self.test_count_var.get().strip())
        seed_base = int(self.seed_base_var.get().strip())
        ss = int(self.supersampling_var.get().strip())
        op_min = float(self.opacity_min_var.get().strip())
        op_max = float(self.opacity_max_var.get().strip())
        if trn_n < 1 or val_n < 1 or tst_n < 1 or ss < 1:
            raise ValueError("Split counts and supersampling must be >= 1.")
        if not (0.0 < op_min <= op_max <= 1.0):
            raise ValueError("Opacity must satisfy 0 < min <= max <= 1.")

        cfg["splits"]["training"]["count"] = trn_n
        cfg["splits"]["training"]["seed_base"] = seed_base
        cfg["splits"]["validation"]["count"] = val_n
        cfg["splits"]["validation"]["seed_base"] = seed_base + 20000
        cfg["splits"]["testing"]["count"] = tst_n
        cfg["splits"]["testing"]["seed_base"] = seed_base + 40000

        rend = cfg.setdefault("rendering", {})
        rend["antialiasing"] = bool(self.antialias_var.get())
        rend["supersampling"] = ss
        cm = self.color_mode_var.get()
        for app_key in ("points_appearance", "lines_appearance"):
            app = rend.setdefault(app_key, {})
            app["color_mode"] = cm
            app["opacity"] = {"min": op_min, "max": op_max}
            if cm == "palette" and not app.get("values"):
                app["values"] = [[0, 0, 0], [200, 30, 30], [30, 60, 200], [20, 140, 60]]

        deg_on = bool(self.deg_enabled_var.get())
        jq_raw = self.jpeg_quality_var.get().strip()
        cfg["degradation"] = {
            "enabled": deg_on,
            "blur_sigma": float(self.blur_sigma_var.get().strip() or 0.0),
            "noise_std": float(self.noise_std_var.get().strip() or 0.0),
            "jpeg_quality": int(jq_raw) if jq_raw else None,
            "fade_factor": float(self.fade_factor_var.get().strip() or 1.0),
        }
        return cfg

    def _set_buttons_busy(self, busy: bool) -> None:
        state_main = tk.DISABLED if busy else tk.NORMAL
        self.btn_generate.configure(state=state_main)
        self.btn_validate.configure(state=state_main)
        self.btn_pack.configure(state=state_main)
        self.btn_stop.configure(state=tk.NORMAL if busy else tk.DISABLED)

    def _start_task(self, action: str) -> None:
        if self._worker_running:
            return
        limit_raw = self.limit_var.get().strip()
        limit_val: Optional[int] = None
        if limit_raw:
            try:
                limit_val = int(limit_raw)
                if limit_val < 1:
                    raise ValueError
            except ValueError:
                messagebox.showerror("Invalid Limit", "Limit / Split must be a positive integer or blank.")
                return

        mode = self.mode_var.get()
        temp_cfg_path: Optional[Path] = None
        try:
            if action in ("generate", "validate") and mode == "single":
                override = self._build_override_config()
                fd, tmp_name = tempfile.mkstemp(prefix="geofoundry_gen_", suffix=".yaml")
                os.close(fd)
                temp_cfg_path = Path(tmp_name)
                with temp_cfg_path.open("w", encoding="utf-8") as f:
                    yaml.safe_dump(override, f, sort_keys=False)
        except Exception as exc:
            if temp_cfg_path and temp_cfg_path.exists():
                temp_cfg_path.unlink(missing_ok=True)
            messagebox.showerror("Invalid Settings", str(exc))
            return

        py_exe = _resolve_python_exe(self.project_root)
        commands: List[tuple] = []
        if action in ("generate", "validate"):
            cmd = [py_exe, "-u", "scripts/generate_dataset_v2.py"]
            if mode == "all":
                cmd.append("--all")
            else:
                cmd.extend(["--config", str(temp_cfg_path)])
            if limit_val is not None and action == "generate":
                cmd.extend(["--limit", str(limit_val)])
            if action == "generate" and self.contact_sheet_var.get():
                cmd.append("--contact-sheet")
            if action == "validate":
                cmd.append("--validate-only")
            label = "VALIDATING..." if action == "validate" else "GENERATING..."
            commands.append((label, cmd))

        if action == "pack" or (action == "generate" and self.auto_pack_var.get()):
            pcmd = [py_exe, "-u", "scripts/pack_dataset.py"]
            if mode == "all":
                pcmd.append("--all")
            else:
                pcmd.extend(["--config", str(self._selected_config_path())])
            if self.force_repack_var.get():
                pcmd.append("--force")
            commands.append(("PACKING...", pcmd))

        self._stop_requested = False
        self._worker_running = True
        self._set_buttons_busy(True)
        self._set_status(commands[0][0])
        self._append_log(f"=== Starting {action.upper()} ({mode}) ===")

        def _worker() -> None:
            ok = True
            try:
                for label, cmd in commands:
                    if self._stop_requested:
                        ok = False
                        break
                    self._log_queue.put(f"__STATUS__:{label}")
                    self._log_queue.put(f"$ {' '.join(cmd)}")
                    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(self.project_root),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                        creationflags=creationflags,
                    )
                    self._active_proc = proc
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        self._log_queue.put(line.rstrip("\r\n"))
                    rc = proc.wait()
                    self._active_proc = None
                    if rc != 0:
                        self._log_queue.put(f"[EXIT CODE {rc}]")
                        ok = False
                        break
            except Exception as exc:
                self._log_queue.put(f"[ERROR] {exc}")
                ok = False
            finally:
                if temp_cfg_path and temp_cfg_path.exists():
                    try:
                        temp_cfg_path.unlink()
                    except OSError:
                        pass
                if self._stop_requested:
                    self._log_queue.put("__DONE__:STOPPED")
                elif ok:
                    self._log_queue.put("__DONE__:DONE")
                else:
                    self._log_queue.put("__DONE__:ERROR")

        threading.Thread(target=_worker, daemon=True).start()
        self._poll_queue()

    def _stop_task(self) -> None:
        self._stop_requested = True
        proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                self._append_log("[Requested stop...]")
            except OSError:
                pass

    def _poll_queue(self) -> None:
        done_status: Optional[str] = None
        while True:
            try:
                msg = self._log_queue.get_nowait()
            except queue.Empty:
                break
            if msg.startswith("__STATUS__:"):
                self._set_status(msg.split(":", 1)[1])
            elif msg.startswith("__DONE__:"):
                done_status = msg.split(":", 1)[1]
            else:
                self._append_log(msg)

        if done_status is not None:
            self._worker_running = False
            self._set_buttons_busy(False)
            self._set_status(done_status)
            self._append_log(f"=== Finished: {done_status} ===\n")
            if done_status == "DONE" and self._on_dataset_ready is not None:
                try:
                    self._on_dataset_ready()
                except Exception:
                    pass
            return

        if self._worker_running:
            self._poll_after_id = self.root.after(120, self._poll_queue)
