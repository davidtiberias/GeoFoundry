# GeoFoundry

**Geometric Intelligence Research Lab** — Progressive geometric learning from fundamental primitives (dots & lines) to architectural raster reconstruction.

> **Core Principle:** Keep three layers strictly separated: deterministic mathematical truth (**GeoCore**), neural perception from pixels (**GeoMind**), and objective measurement/inspection (**GeoEvaluator**, **GeoInspector**, and the **Native Desktop Monitor**).

---

## Architecture & Modules

| Module | Location | Responsibility |
| --- | --- | --- |
| **GeoCore** | `src/geometry/` | Pure Python + NumPy deterministic truth engine (**zero PyTorch dependency**): `point.py` (points, Gaussian heatmaps, multi-peak NMS, 1-to-1 matching) and `line.py` (segments, projections, intersections, `R0`–`R4` relationships, line masks, endpoint heatmaps). |
| **GeoGenerator** | `src/data/` | Procedural synthetic dataset generator: v1 (`geometry_factory.py`, `renderer.py`, `dataset.py`) for Stage 01 / 01B.1, plus v2 (`v2_generator.py`, `v2_renderer.py`, `v2_validator.py`, `v2_dataset.py`) for unified `D01`–`D08` with `schema_version: "2.0"` and backward-compatible v1 loading. |
| **GeoMind** | `src/models/` | Modular PyTorch networks: shared `ConvEncoder`, `KeypointHeatmapHead`, `LineHead`, single-head `PointDetector`, and shared-encoder `MultiHeadGeoDetector`. |
| **GeoTrainer** | `src/training/` | Explicit PyTorch training loop with atomic checkpoints, **top-3 best retention**, `last_checkpoint.pt` every epoch, clean interrupt/resume (`--resume`), and model promotion registry (`registry.py`). |
| **GeoEvaluator & GeoInspector** | `src/evaluation/` | Objective point metrics (precision, recall, count accuracy, 1-to-1 localization error), line metrics (IoU, Dice), failure categorization, and Matplotlib diagnostics/contact sheets. |
| **GeoInference** | `src/inference/` | Checkpoint-driven `GeometryPredictor` decoupled from any UI (`in_channels=1` or `3`, single-point or multi-point NMS). |
| **Native Desktop Monitor** | `src/monitor/` | Lightweight Tkinter + Matplotlib (`TkAgg`) desktop GUI (no browser/web server): live status, zoomable loss/LR/metric graphs, 4-panel Visual Prediction Inspector, Dataset Inspector, and detached process controls. |

Full Dataset v2 spec: [docs/DATASET_SPEC_V2.md](docs/DATASET_SPEC_V2.md).

---

## Project Layout (Models & Artifacts)

```plaintext
GeoFoundry/
├── configs/
│   ├── stage_01.yaml                 # v1 Stage 01: Single black dot (grayscale)
│   ├── stage_01b_1.yaml              # v1 Stage 01B.1: 1-10 black dots (RGB)
│   └── v2/D01.yaml .. D08.yaml       # v2 Curriculum: 8 configs (34,000 total)
├── datasets/generated/               # Generated PNG + JSON datasets (gitignored)
├── docs/DATASET_SPEC_V2.md           # Formal universal dataset specification v2
├── experiments/                      # Immutable experiment history (gitignored)
│   └── stage_01/
│       ├── single_point/experiment_001/
│       └── multiple_dots/experiment_001/
│           ├── checkpoints/
│           │   ├── best_model.pt              # Mirror of rank #1 best model
│           │   ├── best_epoch_XXX_score_Y.pt  # Top-3 best retained only
│           │   ├── best_checkpoints.json      # Top-3 leaderboard
│           │   └── last_checkpoint.pt         # Full resume state (saved every epoch)
│           ├── metrics/metrics.csv
│           ├── predictions/
│           ├── status.json
│           ├── val_predictions.json
│           └── report.json
├── models/approved/                  # Only validated, promoted checkpoints (*.pt gitignored)
│   └── registry.json
├── scripts/                          # CLI entrypoints
├── src/                              # Core library modules
└── tests/                            # Automated pytest suite
```

---

## Quick Start (One-Click Scripts)

| Script | Purpose |
| --- | --- |
| **`run_monitor.bat`** | **Daily driver.** Launches the Native Desktop Training Monitor to start, pause, resume, stop, inspect live graphs, check predictions, and browse datasets. |
| **`generate_dataset.bat`** | Generate & validate datasets only (v1 Stage 01 / 01B.1, v2 single `D01`–`D08`, or all 8 v2 configs) with automatic contact sheets. |
| **`run_stage_01.bat`** | Menu to **[R] Resume** interrupted Stage 01B.1 safely, or run a fresh full pipeline (tests → dataset → train → evaluate → monitor). |

---

## Setup & Tests

The project uses `.venv` backed by Miniconda Python 3.9 (`torch 2.7.0+cpu`, `numpy`, `pillow`, `matplotlib`, `pyyaml`, `pytest`).

```powershell
# Optional: activate venv
.\.venv\Scripts\activate

# Run full automated test suite
.\.venv\Scripts\pytest.exe -v
```

---

## How to Generate Datasets

### v1 Datasets (Stage 01 / 01B.1)
```powershell
# Stage 01 — Single dot (2000 train / 400 val / 400 test)
.\.venv\Scripts\python.exe scripts\generate_dataset.py --config configs\stage_01.yaml

# Stage 01B.1 — Multiple black dots, 1-10, RGB (3000 train / 600 val / 600 test)
.\.venv\Scripts\python.exe scripts\generate_dataset.py --config configs\stage_01b_1.yaml

# Preview contact sheet
.\.venv\Scripts\python.exe scripts\visualize.py --dataset datasets\generated\stage_01b_1\training --output datasets\generated\stage_01b_1\training_contact_sheet.png
```

### v2 Datasets (`D01`–`D08`, Schema v2.0)
```powershell
# Quick preview of all 8 configs (25 samples/split + contact sheets)
.\.venv\Scripts\python.exe scripts\generate_dataset_v2.py --all --limit 25 --contact-sheet

# Generate one full config (e.g., D05: 1 dot + 1 line)
.\.venv\Scripts\python.exe scripts\generate_dataset_v2.py --config configs\v2\D05.yaml --contact-sheet

# Generate full 34,000-sample v2 collection (D01-D08)
.\.venv\Scripts\python.exe scripts\generate_dataset_v2.py --all --contact-sheet

# Validate existing splits without regenerating
.\.venv\Scripts\python.exe scripts\generate_dataset_v2.py --all --validate-only
```

---

## How to Train (and Safely Interrupt / Resume)

Training saves **`checkpoints/last_checkpoint.pt` every epoch** (plus on `Stop` or `Ctrl+C`) and keeps **only the best 3** epoch checkpoints (`keep_best_k: 3`, mirroring rank #1 to `checkpoints/best_model.pt`). All writes are atomic (`.tmp` + replace).

### Start a fresh run
```powershell
# Stage 01 (Single Point)
.\.venv\Scripts\python.exe scripts\train.py --config configs\stage_01.yaml

# Stage 01B.1 (Multiple Black Dots)
.\.venv\Scripts\python.exe scripts\train.py --config configs\stage_01b_1.yaml
```

### Interrupt & Resume anytime
- Stop cleanly using **Stop** in the desktop monitor or **`Ctrl+C`** in the terminal.
- Resume later from where it stopped (appends cleanly to `metrics/metrics.csv` without duplicating headers):
  ```powershell
  # Auto-resume from <output_dir>/checkpoints/last_checkpoint.pt
  .\.venv\Scripts\python.exe scripts\train.py --config configs\stage_01b_1.yaml --resume

  # Or resume from a specific checkpoint
  .\.venv\Scripts\python.exe scripts\train.py --config configs\stage_01b_1.yaml --resume-from experiments\stage_01\multiple_dots\experiment_001\checkpoints\best_model.pt
  ```
- In **`run_monitor.bat`**, clicking **Resume** unpauses a paused run, or relaunches a `stopped` / `idle` run with `--resume` when `last_checkpoint.pt` exists.

---

## How to Evaluate & Promote Approved Models

```powershell
# Evaluate on unseen testing split (writes eval_testing.json + visual diagnostics)
.\.venv\Scripts\python.exe scripts\evaluate.py --config configs\stage_01b_1.yaml --experiment experiments\stage_01\multiple_dots\experiment_001 --split testing

# Promote a validated checkpoint into models/approved/ and update registry.json
.\.venv\Scripts\python.exe scripts\promote_model.py ^
  --checkpoint experiments\stage_01\multiple_dots\experiment_001\checkpoints\best_model.pt ^
  --name geo_multiple_point_detector_v001 ^
  --stage stage_01/multiple_dots ^
  --experiment-id experiment_001 ^
  --eval-report experiments\stage_01\multiple_dots\experiment_001\eval_testing.json
```

---

## How to Run Inference

### Option 1: Native Desktop Monitor (Visual Inspection)
Double-click **`run_monitor.bat`**, open the **Visual Prediction Inspector** tab, select the config/checkpoint (from `models/approved/` or any experiment), filter by `All` / `Failed Only` / `Passed Only`, and step through samples. You will see:
1. Original Input
2. Ground-Truth Annotation (`+`)
3. Raw Predicted Heatmap
4. Overlay with predicted points (`x`), connecting error lines, pixel/normalized error, confidence, and `FP`/`FN` counts.

### Option 2: Python API (`GeometryPredictor`)
```python
from src.inference.predictor import GeometryPredictor

# Stage 01B.1 multi-dot RGB detector (use in_channels=1, multi_point=False for Stage 01)
predictor = GeometryPredictor(
    checkpoint_path="models/approved/geo_multiple_point_detector_v001.pt",
    device="cpu",
    in_channels=3,
    base_channels=16,
    confidence_threshold=0.35,
    multi_point=True,
    min_peak_distance=5,
)

result = predictor.predict("path/to/image.png")
print(result["points"])     # [{"id": 0, "x": ..., "y": ..., "confidence": ...}, ...]
# result["heatmap"]         # 2D numpy float32 array in [0, 1]
```

---

## Current Status — What Has Been Done

- [x] Full Stage 01 foundation (`GeoCore`, `GeoGenerator`, `GeoMind`, `GeoTrainer`, `GeoEvaluator`, `GeoInspector`, `GeoInference`).
- [x] Stage 01 single-point baseline trained (`experiments/stage_01/experiment_001/report.json`): **0.4031 px** mean error, **1.0** precision/recall, **100%** pass rate.
- [x] Stage 01B.1 multiple black dots (`1–10` RGB) implemented with multi-peak NMS and 1-to-1 matching. Previous run reached **0.4166 px** best validation error by epoch 13/20 (`val_loss = 0.000117`, stopped cleanly — ready to resume or evaluate).
- [x] Native desktop AI Training Monitor (`tkinter` + `matplotlib` `TkAgg`, detached subprocess control, live graphs, prediction & dataset inspectors).
- [x] Standardized `experiments/` vs. `models/approved/` registry layout with `scripts/promote_model.py`.
- [x] Atomic every-epoch checkpointing (`last_checkpoint.pt`), **top-3 best retention** (`best_checkpoints.json` + `best_model.pt` mirror), and `--resume` support.
- [x] Formalized [Dataset Specification v2](docs/DATASET_SPEC_V2.md) and implemented `GeoCore` `line.py`, `GeoGenerator` v2 (`D01`–`D08`, `R0`–`R4`, mode-preserving RGB degradations, hard-gate validator, cross-split seed checks), `GeoV2Dataset`, `LineHead`, `MultiHeadGeoDetector`, and `line_metrics.py`.
- [x] Updated one-click scripts (`run_monitor.bat`, `generate_dataset.bat`, `run_stage_01.bat`).
- [x] Verified full automated test suite: **29 passed in 17.27s** (`.\.venv\Scripts\pytest.exe -v`).

---

## Roadmap — What Is Planned Next

1. **Finish & Promote Stage 01B.1:** Resume epoch 14–20 (or evaluate current best), verify on frozen `testing` split, and promote to `models/approved/`.
2. **Stage 01B.2–01B.5 Variations:** Progressively introduce grayscale dots, RGB colored dots, dense counts (`10–20`), opacity, and controlled blur/noise while checking Stage 01 regression.
3. **v2 Replay Trainer (`E01`–`E08`):** Build a replay-aware training script for `MultiHeadGeoDetector` that trains progressively across `D01`–`D08` with stratified replay to prevent catastrophic forgetting.
4. **Line & Relationship Monitoring:** Extend `scripts/evaluate.py` and the Native Desktop Monitor overlay to visualize predicted vs. ground-truth line segments, IoU/Dice, and `R1`–`R4` contact/intersection markers.
5. **Small Cleanup:** Update legacy v1 `src/data/augmentation.py` to preserve image mode (`"RGB"` vs. `"L"`) when adding noise (already fixed in `src/data/v2_renderer.py`).
6. **Later Milestones:** `M04` geometric relationships & implicit points → `M05` connected polylines/graphs → `M06` polygons → `M07` quadratic/cubic Bézier curves → `M08` architectural raster drawings.
