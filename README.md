# GeoFoundry

Synthetic geometric dataset generation, multi-head point and line detection training, evaluation, inference, and a local monitoring dashboard.

---

## Overview

GeoFoundry provides an end-to-end pipeline for:

- **Geometric Primitives & Data Generation (v1 & v2):** Procedural point and line geometry creation, rendering, annotation writing, validation, feed randomization, augmentation, and packed dataset storage.
- **Multi-Head Detection Models:** Modular encoder paired with keypoint and line detection heads alongside a standalone point detector.
- **Training, Checkpointing & Model Promotion:** Training workflows (`train.py` and `train_v2.py`), checkpoint resume utilities, validation loops, and an approved model registry (`models/approved/registry.json`).
- **Evaluation & Visualization:** Point and line metrics, visual diagnostics, and predictor auditing.
- **Desktop Monitor UI:** Integrated monitoring interface (`run_monitor.bat` / `scripts/launch_monitor.py`) with dedicated dataset generator and inference tabs.

---

## Repository Structure

```text
GeoFoundry/
├── configs/
│   └── v2/
│       ├── ALL.yaml            # Combined v2 dataset configuration
│       └── D01.yaml – D10.yaml # Individual v2 dataset subset/domain configs
├── docs/
│   ├── DATASET_SPEC_V2.md      # Specification for the v2 synthetic dataset
│   └── init.md                 # Initial design/architecture notes
├── models/
│   └── approved/
│       └── registry.json       # Registry tracking promoted/approved models
├── scripts/
│   ├── generate_dataset.py     # v1 dataset generation CLI
│   ├── generate_dataset_v2.py  # v2 dataset generation CLI
│   ├── pack_dataset.py         # Dataset packing utility
│   ├── train.py                # Training entry point
│   ├── evaluate.py             # Evaluation entry point
│   ├── visualize.py            # Visualization entry point
│   ├── promote_model.py        # Promote validated checkpoints to approved registry
│   └── launch_monitor.py       # Monitor GUI launcher
├── src/
│   ├── data/                   # v1/v2 generators, renderers, validators, packed dataset, augmentation, feed randomization
│   ├── geometry/               # Core Point and Line geometric representations
│   ├── models/                 # Encoder, KeypointHead, LineHead, MultiHeadDetector, PointDetector
│   ├── training/               # v1/v2 training loops, losses, checkpointing, validation, model registry
│   ├── evaluation/             # Metrics, line metrics, visualization helpers
│   ├── inference/              # Predictor pipeline
│   ├── monitor/                # Monitor app, IPC/comm layer, generator tab, inference tab
│   └── utils/                  # Config loading, logging, deterministic seeding
├── tests/                      # Pytest suite covering geometry, datasets, models, training, monitor, reproducibility, and predictor audits
├── pytest.ini
├── requirements.txt
└── run_monitor.bat             # Windows launcher for the monitoring dashboard
```

---

## Setup

```bash
git clone [https://github.com/davidtiberias/geofoundry.git](https://github.com/davidtiberias/geofoundry.git)
cd geofoundry
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
```

> *Verify exact Python version requirements and optional CUDA/PyTorch instructions against `requirements.txt`.*

---

## Usage

### 1. Generate Synthetic Datasets

```bash
# Legacy v1 pipeline
python scripts/generate_dataset.py --help

# v2 pipeline (configs live in configs/v2/ALL.yaml and D01.yaml–D10.yaml)
python scripts/generate_dataset_v2.py --help

# Pack generated datasets for faster loading / randomized feeding
python scripts/pack_dataset.py --help
```

### 2. Train & Promote Models

```bash
python scripts/train.py --help
python scripts/evaluate.py --help
python scripts/visualize.py --help
python scripts/promote_model.py --help
```

### 3. Launch the Monitoring Interface

On Windows:

```bat
run_monitor.bat
```

Or via Python:

```bash
python scripts/launch_monitor.py
```

The monitor exposes controls for training telemetry, dataset generation (`tab_generator.py`), and interactive inference (`tab_inference.py`).

---

## Testing

```bash
pytest
```

The test suite covers:

- Geometry primitives (`test_geometry.py`)
- v1 and v2 dataset generation/validation (`test_dataset.py`, `test_v2_dataset.py`, `test_packed_and_random_feed.py`)
- Model architecture and multi-head training (`test_model.py`, `test_multihead_training.py`)
- Checkpointing, resume, and reproducibility (`test_checkpoint_resume.py`, `test_reproducibility.py`)
- Stage validation and predictor auditing (`test_stage_01b.py`, `test_predictor_audit.py`)
- Monitor UI/communication layer (`test_monitor.py`)

---

## Documentation

- [`docs/DATASET_SPEC_V2.md`](docs/DATASET_SPEC_V2.md) — v2 dataset schema and specification
- [`docs/init.md`](docs/init.md) — Initial project notes and architectural context

---

## License

*Add a `LICENSE` file and declare the selected license here.*