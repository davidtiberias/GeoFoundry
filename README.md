# GeoFoundry

**Geometric Intelligence Research Lab** — Progressive geometric learning from fundamental primitives to architectural raster reconstruction.

## Architecture & Naming

- **GeoCore** (`src/geometry/`): Pure Python + NumPy deterministic Geometry Truth Engine (zero PyTorch dependency).
- **GeoGenerator** (`src/data/`): Procedural synthetic dataset generator (geometry factory, supersampled antialiased Pillow renderer, controlled augmentation, immutable JSON annotations, automated validator).
- **GeoMind** (`src/models/`): Modular PyTorch vision encoder + keypoint heatmap detector (`PointDetector`, starting with Stage 01 single-point detection).
- **GeoTrainer** (`src/training/`): Explicit, reproducible PyTorch training loop, losses, validation, and checkpointing.
- **GeoEvaluator & GeoInspector** (`src/evaluation/`): Objective metrics (precision, recall, localization error, failure categorization), regression gates, and Matplotlib visual diagnostics.
- **GeoInference** (`src/inference/`): Checkpoint-driven `GeometryPredictor` decoupled from any UI.

## Setup

```powershell
# Activate virtual environment
.\.venv\Scripts\activate
```

## Stage 01 Workflow (Single-Point Detection)

1. **Run unit & integration tests**:
   ```powershell
   .\.venv\Scripts\pytest.exe
   ```
2. **Generate Stage 01 synthetic dataset** (2,000 train / 400 val / 400 test, split by seed family):
   ```powershell
   .\.venv\Scripts\python.exe scripts/generate_dataset.py --config configs/stage_01.yaml
   ```
3. **Train GeoMind Point-001**:
   ```powershell
   .\.venv\Scripts\python.exe scripts/train.py --config configs/stage_01.yaml
   ```
4. **Evaluate & inspect failures**:
   ```powershell
   .\.venv\Scripts\python.exe scripts/evaluate.py --config configs/stage_01.yaml --experiment experiments/stage_01/experiment_001
   ```
5. **Visualize dataset contact sheet or prediction diagnostics**:
   ```powershell
   .\.venv\Scripts\python.exe scripts/visualize.py --dataset datasets/generated/stage_01/training --output datasets/generated/stage_01/training_contact_sheet.png
   ```
