"""Tests for MultiHeadGeoDetector training (D03 line-only, D05 mixed) and PointDetector transfer."""

import copy
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from scripts.generate_dataset_v2 import generate_split_v2
from src.inference.predictor import GeometryPredictor
from src.models.point_detector import PointDetector
from src.training.checkpoint import save_checkpoint
from src.training.train_v2 import train_v2_multihead
from src.utils.config import load_config


def test_transfer_point_detector_to_multihead_d03_line_only(tmp_path: Path):
    # Create a PointDetector checkpoint (simulating D02 best_model.pt)
    src_model = PointDetector(in_channels=3, base_channels=4)
    src_opt = torch.optim.Adam(src_model.parameters(), lr=1e-3)
    src_ckpt = tmp_path / "d02_best.pt"
    save_checkpoint(src_model, src_opt, epoch=10, metrics={}, path=src_ckpt)

    cfg = copy.deepcopy(load_config("configs/v2/D03.yaml"))
    ds_root = tmp_path / "ds"
    generate_split_v2(cfg, "training", root_dir=ds_root, limit=4)
    generate_split_v2(cfg, "validation", root_dir=ds_root, limit=2)

    exp_dir = tmp_path / "exp_d03"
    cfg["dataset"] = {
        "name": "d03_test",
        "stage": "M02",
        "root_dir": str(ds_root / "D03"),
        "resolution": cfg["resolution"],
        "geometry": {"type": "line"},
    }
    cfg["experiment"] = {
        "id": "d03_test",
        "stage": "M02",
        "hypothesis": "test D03 transfer",
        "seed": 123,
        "output_dir": str(exp_dir),
    }
    cfg["model"] = {"in_channels": 3, "base_channels": 4, "heatmap_sigma": 2.5}
    cfg["training"] = {
        "device": "cpu",
        "epochs": 1,
        "batch_size": 2,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "keep_best_k": 3,
        "num_workers": 0,
        "deterministic": True,
    }
    cfg["evaluation"] = {"confidence_threshold": 0.35, "tolerance_px": 2.0, "min_peak_distance": 5}

    report = train_v2_multihead(cfg, init_from=src_ckpt)
    assert report["status"] == "completed"
    assert report["architecture"] == "multi_head"

    best_ckpt = exp_dir / "checkpoints" / "best_model.pt"
    assert best_ckpt.exists()

    predictor = GeometryPredictor(checkpoint_path=best_ckpt, in_channels=3, base_channels=4)
    assert predictor.is_multi_head is True
    rgb = Image.fromarray(np.full((128, 128, 3), 255, dtype=np.uint8), mode="RGB")
    res = predictor.predict(rgb)
    assert res["line_mask"].shape == (128, 128)
    assert res["endpoint_heatmap"].shape == (128, 128)


def test_multihead_training_d05_mixed_dots_and_lines(tmp_path: Path):
    cfg = copy.deepcopy(load_config("configs/v2/D05.yaml"))
    ds_root = tmp_path / "ds"
    generate_split_v2(cfg, "training", root_dir=ds_root, limit=4)
    generate_split_v2(cfg, "validation", root_dir=ds_root, limit=2)

    exp_dir = tmp_path / "exp_d05"
    cfg["dataset"] = {
        "name": "d05_test",
        "stage": "M03",
        "root_dir": str(ds_root / "D05"),
        "resolution": cfg["resolution"],
        "geometry": {"type": "mixed_primitives"},
    }
    cfg["experiment"] = {
        "id": "d05_test",
        "stage": "M03",
        "hypothesis": "test D05 mixed",
        "seed": 456,
        "output_dir": str(exp_dir),
    }
    cfg["model"] = {"in_channels": 3, "base_channels": 4, "heatmap_sigma": 2.5}
    cfg["training"] = {
        "device": "cpu",
        "epochs": 1,
        "batch_size": 2,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "keep_best_k": 3,
        "num_workers": 0,
        "deterministic": True,
    }
    cfg["evaluation"] = {"confidence_threshold": 0.35, "tolerance_px": 2.0, "min_peak_distance": 5}

    report = train_v2_multihead(cfg)
    assert report["status"] == "completed"
    assert (exp_dir / "checkpoints" / "last_checkpoint.pt").exists()
    assert (exp_dir / "checkpoints" / "best_model.pt").exists()


def test_joint_replay_training_across_point_line_and_mixed(tmp_path: Path):
    ds_root = tmp_path / "ds"
    roots = []
    for cid in ("D01", "D03", "D05"):
        c = copy.deepcopy(load_config(f"configs/v2/{cid}.yaml"))
        generate_split_v2(c, "training", root_dir=ds_root, limit=3)
        generate_split_v2(c, "validation", root_dir=ds_root, limit=2)
        roots.append(str(ds_root / cid))

    exp_dir = tmp_path / "exp_all"
    cfg = {
        "experiment": {
            "id": "all_replay_test",
            "stage": "M03",
            "hypothesis": "joint replay masking",
            "seed": 789,
            "output_dir": str(exp_dir),
        },
        "dataset": {
            "name": "replay_test",
            "stage": "M03",
            "root_dir": roots[-1],
            "dataset_roots": roots,
            "resolution": {"width": 128, "height": 128, "channels": 3},
            "geometry": {"type": "mixed_primitives"},
        },
        "geometry": {"points": {"enabled": True}, "lines": {"enabled": True}},
        "model": {"in_channels": 3, "base_channels": 4, "heatmap_sigma": 2.5},
        "training": {
            "device": "cpu",
            "epochs": 1,
            "batch_size": 3,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "keep_best_k": 3,
            "num_workers": 0,
            "deterministic": True,
        },
        "evaluation": {"confidence_threshold": 0.35, "tolerance_px": 2.0, "min_peak_distance": 5},
    }

    report = train_v2_multihead(cfg)
    assert report["status"] == "completed"
    assert report["architecture"] == "multi_head"
    assert (exp_dir / "checkpoints" / "best_model.pt").exists()
    assert (exp_dir / "checkpoints" / "last_checkpoint.pt").exists()
