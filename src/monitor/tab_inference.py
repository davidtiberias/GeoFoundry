"""Interactive Paint/Draw + Image Upload Inference tab for the GeoFoundry Monitor."""

from pathlib import Path
import time
import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, ttk
from typing import Any, Callable, Dict, List, Optional, Tuple

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from src.inference.predictor import GeometryPredictor


BG_CARD = "#ffffff"
BG_CONSOLE = "#f6f8fa"
BG_PILL = "#eef2f6"
BORDER_COLOR = "#d8dee6"
TEXT_PRIMARY = "#1f2937"
TEXT_MUTED = "#5b6472"

MODEL_SIZE = 128
DISPLAY_SCALE = 3  # 384x384 interactive canvas -> exact 128x128 raster
CANVAS_PX = MODEL_SIZE * DISPLAY_SCALE

COLOR_SWATCHES = [
    ("Black", "#000000"),
    ("Gray", "#666666"),
    ("Red", "#dc2626"),
    ("Blue", "#2563eb"),
    ("Green", "#16a34a"),
    ("Orange", "#ea580c"),
]


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) == 6:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return (0, 0, 0)


def _style_axis_frame(ax, border_color: str = BORDER_COLOR) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(border_color)
        spine.set_linewidth(1.0)


class InferenceTab:
    """Interactive Inference tab supporting paint/draw primitives and image upload."""

    def __init__(
        self,
        parent: tk.Widget,
        project_root: Path,
        checkpoint_path_var: tk.StringVar,
        ckpt_display_var: tk.StringVar,
        make_card: Callable[..., tk.Frame],
        on_load_checkpoint: Callable[[], None],
        attach_tooltip: Callable[[tk.Widget, Callable[[], str]], None],
    ) -> None:
        self.parent = parent
        self.project_root = Path(project_root)
        self.checkpoint_path_var = checkpoint_path_var
        self.ckpt_display_var = ckpt_display_var
        self._make_card = make_card
        self._on_load_checkpoint = on_load_checkpoint
        self._attach_tooltip = attach_tooltip

        # Exact 128x128 backing image + undo history
        self.image = Image.new("RGB", (MODEL_SIZE, MODEL_SIZE), (255, 255, 255))
        self._undo_stack: List[Image.Image] = []
        self._tk_preview: Optional[ImageTk.PhotoImage] = None

        # Drawing state
        self.tool_var = tk.StringVar(value="dot")  # dot | line | freehand | eraser
        self.brush_size_var = tk.IntVar(value=3)
        self.draw_color_var = tk.StringVar(value="#000000")
        self.auto_run_var = tk.BooleanVar(value=False)
        self._drag_start: Optional[Tuple[float, float]] = None
        self._last_pt: Optional[Tuple[float, float]] = None
        self._preview_line_id: Optional[int] = None

        # Inference settings
        self.device_var = tk.StringVar(value="auto")
        self.conf_thresh_var = tk.StringVar(value="0.35")
        self.line_thresh_var = tk.StringVar(value="0.50")
        self.nms_dist_var = tk.StringVar(value="5")
        self.summary_var = tk.StringVar(value="Draw on the canvas or upload an image, then click Run Inference.")

        self._predictor_cache: Optional[GeometryPredictor] = None
        self._predictor_key: Optional[Tuple[Any, ...]] = None

        self._build_ui()
        self._refresh_canvas_image()
        self._draw_empty_results()

    def _build_ui(self) -> None:
        # ---- Top control card ----
        top_card = self._make_card(self.parent, padding=10)
        top_card.pack(fill=tk.X, pady=(10, 8))
        bar = top_card._inner  # type: ignore[attr-defined]

        ttk.Label(bar, text="Checkpoint:", style="CardTitle.TLabel").pack(side=tk.LEFT, padx=(0, 4))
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
            width=30,
        )
        ckpt_chip.pack(side=tk.LEFT, padx=(0, 4))
        self._attach_tooltip(ckpt_chip, self.checkpoint_path_var.get)
        ttk.Button(bar, text="Load Ckpt", style="Small.TButton", command=self._on_load_checkpoint).pack(side=tk.LEFT, padx=(0, 10))

        tk.Frame(bar, bg=BORDER_COLOR, width=1, height=22).pack(side=tk.LEFT, padx=4)

        ttk.Label(bar, text="Device:", style="Card.TLabel").pack(side=tk.LEFT, padx=(6, 2))
        ttk.Combobox(bar, textvariable=self.device_var, values=["auto", "cuda", "cpu"], width=6, state="readonly").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(bar, text="Conf:", style="Card.TLabel").pack(side=tk.LEFT)
        ttk.Entry(bar, textvariable=self.conf_thresh_var, width=5).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(bar, text="Line:", style="Card.TLabel").pack(side=tk.LEFT)
        ttk.Entry(bar, textvariable=self.line_thresh_var, width=5).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(bar, text="NMS:", style="Card.TLabel").pack(side=tk.LEFT)
        ttk.Entry(bar, textvariable=self.nms_dist_var, width=4).pack(side=tk.LEFT, padx=(2, 10))

        ttk.Button(bar, text="Upload Image...", command=self.upload_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Run Inference", style="Primary.TButton", command=self.run_inference).pack(side=tk.RIGHT)
        ttk.Checkbutton(bar, text="Auto-Run", style="Card.TCheckbutton", variable=self.auto_run_var).pack(side=tk.RIGHT, padx=(0, 8))

        # ---- Main split area ----
        split = ttk.Frame(self.parent, style="App.TFrame")
        split.pack(fill=tk.BOTH, expand=True)
        split.columnconfigure(0, weight=0)
        split.columnconfigure(1, weight=1)
        split.rowconfigure(0, weight=1)

        # Left card: Interactive Paint/Draw Canvas
        paint_card = self._make_card(split, padding=10)
        paint_card.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 8))
        pb = paint_card._inner  # type: ignore[attr-defined]

        p_hdr = ttk.Frame(pb, style="Card.TFrame")
        p_hdr.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(p_hdr, text="Draw / Input Canvas (128×128)", style="CardTitle.TLabel").pack(side=tk.LEFT)
        ttk.Button(p_hdr, text="Clear", style="Small.TButton", command=self.clear_canvas).pack(side=tk.RIGHT)
        ttk.Button(p_hdr, text="Undo", style="Small.TButton", command=self.undo).pack(side=tk.RIGHT, padx=4)

        # Tool buttons
        tool_row = ttk.Frame(pb, style="Card.TFrame")
        tool_row.pack(fill=tk.X, pady=(0, 6))
        for label, val in (("Dot", "dot"), ("Line", "line"), ("Freehand", "freehand"), ("Eraser", "eraser")):
            tk.Radiobutton(
                tool_row,
                text=label,
                variable=self.tool_var,
                value=val,
                indicatoron=False,
                width=8,
                bg=BG_CONSOLE,
                selectcolor="#dbeafe",
                fg=TEXT_PRIMARY,
                font=("Segoe UI", 8, "bold"),
                relief=tk.SOLID,
                bd=1,
            ).pack(side=tk.LEFT, padx=(0, 4))

        # Brush size + Color swatches
        opt_row = ttk.Frame(pb, style="Card.TFrame")
        opt_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(opt_row, text="Size:", style="Muted.TLabel").pack(side=tk.LEFT)
        tk.Scale(
            opt_row,
            from_=1,
            to=8,
            orient=tk.HORIZONTAL,
            variable=self.brush_size_var,
            length=86,
            showvalue=True,
            bg=BG_CARD,
            highlightthickness=0,
            bd=0,
            font=("Segoe UI", 7),
        ).pack(side=tk.LEFT, padx=(2, 8))

        for _name, hex_c in COLOR_SWATCHES:
            tk.Button(
                opt_row,
                bg=hex_c,
                activebackground=hex_c,
                width=2,
                height=1,
                relief=tk.SOLID,
                bd=1,
                command=lambda c=hex_c: self.draw_color_var.set(c),
            ).pack(side=tk.LEFT, padx=1)
        ttk.Button(opt_row, text="Pick...", style="Small.TButton", command=self._pick_color).pack(side=tk.LEFT, padx=(4, 0))

        canvas_wrap = tk.Frame(pb, bg=BORDER_COLOR, bd=1)
        canvas_wrap.pack(pady=(2, 4))
        self.canvas = tk.Canvas(
            canvas_wrap,
            width=CANVAS_PX,
            height=CANVAS_PX,
            bg="#ffffff",
            cursor="crosshair",
            highlightthickness=0,
        )
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        ttk.Label(
            pb,
            text="Tip: Click for Dot • Drag for Line / Freehand • Upload to draw over an image.",
            style="Muted.TLabel",
        ).pack(anchor=tk.W, pady=(4, 0))

        # Right card: Live Inference Results
        res_card = self._make_card(split, padding=10)
        res_card.grid(row=0, column=1, sticky=tk.NSEW)
        rb = res_card._inner  # type: ignore[attr-defined]

        r_hdr = ttk.Frame(rb, style="Card.TFrame")
        r_hdr.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(r_hdr, textvariable=self.summary_var, style="Pill.TLabel").pack(side=tk.LEFT)

        self.fig = Figure(figsize=(7.2, 4.8), dpi=100, facecolor=BG_CARD)
        self.canvas_fig = FigureCanvasTkAgg(self.fig, master=rb)
        self.toolbar = NavigationToolbar2Tk(self.canvas_fig, rb, pack_toolbar=False)
        self.toolbar.update()
        ttk.Button(r_hdr, text="Save Result PNG", style="Small.TButton", command=self.toolbar.save_figure).pack(side=tk.RIGHT)
        ttk.Button(r_hdr, text="Reset Zoom", style="Small.TButton", command=self.toolbar.home).pack(side=tk.RIGHT, padx=4)

        self.canvas_fig.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        readout_wrap = tk.Frame(rb, bg=BG_CONSOLE, highlightbackground=BORDER_COLOR, highlightthickness=1)
        readout_wrap.pack(fill=tk.X, pady=(6, 0))
        self.readout_text = tk.Text(
            readout_wrap,
            height=4,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("Consolas", 8),
            bg=BG_CONSOLE,
            fg=TEXT_PRIMARY,
            relief=tk.FLAT,
            borderwidth=0,
            padx=6,
            pady=4,
        )
        self.readout_text.pack(fill=tk.X)

    # ---- Drawing actions ----
    def _push_undo(self) -> None:
        self._undo_stack.append(self.image.copy())
        if len(self._undo_stack) > 25:
            self._undo_stack.pop(0)

    def _to_model_xy(self, event_x: float, event_y: float) -> Tuple[float, float]:
        mx = max(0.0, min(MODEL_SIZE - 1.0, event_x / DISPLAY_SCALE))
        my = max(0.0, min(MODEL_SIZE - 1.0, event_y / DISPLAY_SCALE))
        return (mx, my)

    def _active_rgb(self) -> Tuple[int, int, int]:
        if self.tool_var.get() == "eraser":
            return (255, 255, 255)
        return _hex_to_rgb(self.draw_color_var.get())

    def _pick_color(self) -> None:
        chosen = colorchooser.askcolor(initialcolor=self.draw_color_var.get(), title="Choose Draw Color")
        if chosen and chosen[1]:
            self.draw_color_var.set(chosen[1])

    def _refresh_canvas_image(self) -> None:
        resized = self.image.resize((CANVAS_PX, CANVAS_PX), resample=getattr(Image, "Resampling", Image).NEAREST)
        self._tk_preview = ImageTk.PhotoImage(resized)
        self.canvas.delete("bg_img")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self._tk_preview, tags="bg_img")
        self.canvas.tag_lower("bg_img")

    def _on_mouse_down(self, event) -> None:
        mx, my = self._to_model_xy(event.x, event.y)
        self._drag_start = (mx, my)
        self._last_pt = (mx, my)
        tool = self.tool_var.get()

        if tool in ("dot", "freehand", "eraser"):
            self._push_undo()
            r = max(1, int(self.brush_size_var.get()))
            draw = ImageDraw.Draw(self.image)
            draw.ellipse([mx - r, my - r, mx + r, my + r], fill=self._active_rgb())
            self._refresh_canvas_image()
        elif tool == "line":
            self._preview_line_id = self.canvas.create_line(
                event.x,
                event.y,
                event.x,
                event.y,
                fill=self.draw_color_var.get(),
                width=max(1, int(self.brush_size_var.get()) * DISPLAY_SCALE),
                capstyle=tk.ROUND,
            )

    def _on_mouse_drag(self, event) -> None:
        if self._drag_start is None:
            return
        mx, my = self._to_model_xy(event.x, event.y)
        tool = self.tool_var.get()

        if tool in ("freehand", "eraser"):
            draw = ImageDraw.Draw(self.image)
            px, py = self._last_pt or (mx, my)
            r = max(1, int(self.brush_size_var.get()))
            col = self._active_rgb()
            draw.line([(px, py), (mx, my)], fill=col, width=max(1, r * 2))
            draw.ellipse([mx - r, my - r, mx + r, my + r], fill=col)
            self._last_pt = (mx, my)
            self._refresh_canvas_image()
        elif tool == "line" and self._preview_line_id is not None:
            sx, sy = self._drag_start
            self.canvas.coords(self._preview_line_id, sx * DISPLAY_SCALE, sy * DISPLAY_SCALE, event.x, event.y)

    def _on_mouse_up(self, event) -> None:
        if self._drag_start is None:
            return
        mx, my = self._to_model_xy(event.x, event.y)
        tool = self.tool_var.get()

        if tool == "line":
            if self._preview_line_id is not None:
                self.canvas.delete(self._preview_line_id)
                self._preview_line_id = None
            self._push_undo()
            sx, sy = self._drag_start
            w = max(1, int(self.brush_size_var.get()))
            col = self._active_rgb()
            draw = ImageDraw.Draw(self.image)
            draw.line([(sx, sy), (mx, my)], fill=col, width=w)
            r = w * 0.5
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=col)
            draw.ellipse([mx - r, my - r, mx + r, my + r], fill=col)
            self._refresh_canvas_image()

        self._drag_start = None
        self._last_pt = None
        if self.auto_run_var.get():
            self.run_inference()

    def clear_canvas(self) -> None:
        self._push_undo()
        self.image = Image.new("RGB", (MODEL_SIZE, MODEL_SIZE), (255, 255, 255))
        self._refresh_canvas_image()
        self._draw_empty_results()
        if self.auto_run_var.get():
            self.run_inference()

    def undo(self) -> None:
        if not self._undo_stack:
            return
        self.image = self._undo_stack.pop()
        self._refresh_canvas_image()
        if self.auto_run_var.get():
            self.run_inference()

    def upload_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Upload Image for Inference",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"), ("All Files", "*.*")],
        )
        if not path:
            return
        try:
            self._push_undo()
            with Image.open(path) as img:
                resized = img.convert("RGB").resize((MODEL_SIZE, MODEL_SIZE), resample=getattr(Image, "Resampling", Image).LANCZOS)
            self.image = resized
            self._refresh_canvas_image()
            if self.auto_run_var.get() or Path(self.checkpoint_path_var.get()).exists():
                self.run_inference()
        except Exception as exc:
            messagebox.showerror("Upload Failed", str(exc))

    # ---- Inference execution & rendering ----
    def _set_readout(self, text: str) -> None:
        self.readout_text.configure(state=tk.NORMAL)
        self.readout_text.delete("1.0", tk.END)
        self.readout_text.insert(tk.END, text)
        self.readout_text.configure(state=tk.DISABLED)

    def _draw_empty_results(self) -> None:
        self.fig.clear()
        axes = [self.fig.add_subplot(2, 2, i + 1) for i in range(4)]
        titles = ["1. Input (128×128)", "2. Point Heatmap", "3. Line Mask", "4. Overlay"]
        msgs = [
            "Current canvas",
            "Click 'Run Inference'",
            "Line head (multi-head)",
            "Predictions overlay",
        ]
        for ax, t, m in zip(axes, titles, msgs):
            if t.startswith("1."):
                ax.imshow(np.asarray(self.image), vmin=0, vmax=255)
            else:
                ax.set_facecolor(BG_CONSOLE)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.text(0.5, 0.5, m, ha="center", va="center", color=TEXT_MUTED, fontsize=8)
            ax.set_title(t, fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
            _style_axis_frame(ax)
        self.fig.tight_layout(pad=1.2)
        self.canvas_fig.draw_idle()

    def _get_predictor(self) -> GeometryPredictor:
        ckpt = self.checkpoint_path_var.get().strip()
        if not ckpt or not Path(ckpt).exists():
            raise FileNotFoundError(f"Checkpoint not found:\n{ckpt or '(none selected)'}\n\nClick 'Load Ckpt' to select a .pt model.")
        device = self.device_var.get().strip() or "auto"
        conf = float(self.conf_thresh_var.get().strip())
        line_t = float(self.line_thresh_var.get().strip())
        nms = max(1, int(self.nms_dist_var.get().strip()))
        key = (ckpt, device, conf, line_t, nms)
        if self._predictor_cache is None or self._predictor_key != key:
            self._predictor_cache = GeometryPredictor(
                checkpoint_path=ckpt,
                device=device,
                confidence_threshold=conf,
                line_threshold=line_t,
                multi_point=True,
                min_peak_distance=nms,
            )
            self._predictor_key = key
        return self._predictor_cache

    def run_inference(self) -> None:
        try:
            predictor = self._get_predictor()
            t0 = time.perf_counter()
            res = predictor.predict(self.image)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            self.summary_var.set(f"Error: {exc}".splitlines()[0][:80])
            self._set_readout(str(exc))
            return

        arr = np.asarray(self.image)
        pt_hm = res["heatmap"]
        pts = res["points"]
        has_line = "line_mask" in res
        endpoints = res.get("endpoints", [])

        self.fig.clear()
        ax1 = self.fig.add_subplot(2, 2, 1)
        ax2 = self.fig.add_subplot(2, 2, 2)
        ax3 = self.fig.add_subplot(2, 2, 3)
        ax4 = self.fig.add_subplot(2, 2, 4)

        ax1.imshow(arr, vmin=0, vmax=255)
        ax1.set_title("1. Input (128×128)", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)

        ax2.imshow(pt_hm, cmap="hot", vmin=0.0, vmax=1.0)
        ax2.set_title(f"2. Point Heatmap ({len(pts)} peaks • max={float(pt_hm.max()):.2f})", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)

        if has_line:
            ln_m = res["line_mask"]
            ax3.imshow(ln_m, cmap="hot", vmin=0.0, vmax=1.0)
            ax3.set_title(f"3. Line Mask ({res.get('line_active_pixels', 0)} px • max={float(ln_m.max()):.2f})", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
        else:
            ax3.set_facecolor(BG_CONSOLE)
            ax3.set_xlim(0, 1)
            ax3.set_ylim(0, 1)
            ax3.text(0.5, 0.5, "Point-only model\n(no line_head)", ha="center", va="center", color=TEXT_MUTED, fontsize=8)
            ax3.set_title("3. Line Mask (N/A)", fontsize=9, fontweight="bold", color=TEXT_MUTED)

        ax4.imshow(arr, vmin=0, vmax=255)
        if has_line and res.get("line_active_pixels", 0) > 0:
            ax4.imshow(res["line_mask"], cmap="Reds", alpha=0.45, vmin=0.0, vmax=1.0)
        if pts:
            ax4.scatter([p["x"] for p in pts], [p["y"] for p in pts], c="#ef4444", s=55, marker="x", linewidths=1.5, label="Point")
        if endpoints:
            ax4.scatter([e["x"] for e in endpoints], [e["y"] for e in endpoints], c="#f59e0b", s=26, marker="D", label="Endpoint")
        if pts or endpoints:
            ax4.legend(loc="upper right", fontsize=7)
        ax4.set_title("4. Prediction Overlay", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)

        for ax in (ax1, ax2, ax3, ax4):
            _style_axis_frame(ax)

        self.fig.tight_layout(pad=1.2)
        self.canvas_fig.draw_idle()

        summary = f"{res.get('architecture', '?')}  •  {predictor.device.upper()}  •  {len(pts)} pts"
        if has_line:
            summary += f"  •  {res.get('line_active_pixels', 0)} line px  •  {len(endpoints)} ep"
        summary += f"  •  {elapsed_ms:.1f} ms"
        self.summary_var.set(summary)

        lines_out = []
        if pts:
            pts_str = ", ".join(f"({p['x']:.1f}, {p['y']:.1f}, c={p['confidence']:.2f})" for p in pts[:20])
            lines_out.append(f"Points ({len(pts)}): {pts_str}")
        else:
            lines_out.append("Points (0): none above threshold")
        if has_line:
            if endpoints:
                ep_str = ", ".join(f"({e['x']:.1f}, {e['y']:.1f}, c={e['confidence']:.2f})" for e in endpoints[:20])
                lines_out.append(f"Endpoints ({len(endpoints)}): {ep_str}")
            else:
                lines_out.append("Endpoints (0): none above threshold")
        self._set_readout("\n".join(lines_out))
