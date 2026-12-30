"""Tests for packed.pt datasets, exact randomized feed transforms, and balanced sampling."""

import copy
from pathlib import Path

import pytest
import torch

from scripts.generate_dataset_v2 import generate_split_v2
from src.data.feed_randomization import (
    _hflip_coords,
    _rot90_ccw_coords,
    _vflip_coords,
    apply_randomized_feed,
)
from src.data.packed_dataset import PackedGeoV2Dataset, pack_split_directory
from src.data.v2_dataset import GeoV2Dataset
from src.training.train_v2 import _build_balanced_sampler, train_v2_multihead
from src.utils.config import load_config


def test_exact_geometric_transforms_align_pixels_and_coords():
    w, h = 16, 16
    img = torch.zeros((3, h, w), dtype=torch.float32)
    px, py = 3, 11
    x1, y1, x2, y2 = 2, 4, 13, 9
    img[:, py, px] = 1.0
    img[:, y1, x1] = 0.8
    img[:, y2, x2] = 0.6

    pts = torch.tensor([[float(px), float(py)]], dtype=torch.float32)
    lines = torch.tensor([[float(x1), float(y1), float(x2), float(y2)]], dtype=torch.float32)

    # Horizontal flip
    img_hf = torch.flip(img, dims=(2,))
    pts_hf, ln_hf = _hflip_coords(pts, lines, w)
    assert float(img_hf[0, int(pts_hf[0, 1]), int(pts_hf[0, 0])]) == pytest.approx(1.0)
    assert float(img_hf[0, int(ln_hf[0, 1]), int(ln_hf[0, 0])]) == pytest.approx(0.8)
    assert float(img_hf[0, int(ln_hf[0, 3]), int(ln_hf[0, 2])]) == pytest.approx(0.6)

    # Vertical flip
    img_vf = torch.flip(img, dims=(1,))
    pts_vf, ln_vf = _vflip_coords(pts, lines, h)
    assert float(img_vf[0, int(pts_vf[0, 1]), int(pts_vf[0, 0])]) == pytest.approx(1.0)
    assert float(img_vf[0, int(ln_vf[0, 1]), int(ln_vf[0, 0])]) == pytest.approx(0.8)
    assert float(img_vf[0, int(ln_vf[0, 3]), int(ln_vf[0, 2])]) == pytest.approx(0.6)

    # All 90-degree CCW rotations
    for k in (1, 2, 3):
        img_r = torch.rot90(img, k, dims=(1, 2))
        pts_r, ln_r = _rot90_ccw_coords(pts, lines, w, h, k)
        assert float(img_r[0, int(pts_r[0, 1]), int(pts_r[0, 0])]) == pytest.approx(1.0)
        assert float(img_r[0, int(ln_r[0, 1]), int(ln_r[0, 0])]) == pytest.approx(0.8)
        assert float(img_r[0, int(ln_r[0, 3]), int(ln_r[0, 2])]) == pytest.approx(0.6)

    # Full randomized wrapper preserves shapes and bounds
    out_img, out_pts, out_lines = apply_randomized_feed(img, pts, lines)
    assert out_img.shape == img.shape
    assert float(out_img.min()) >= 0.0 and float(out_img.max()) <= 1.0
    assert out_pts.shape == pts.shape
    assert out_lines.shape == lines.shape


def test_pack_split_matches_raw_dataset_and_trains(tmp_path: Path):
    cfg = copy.deepcopy(load_config("configs/v2/D05.yaml"))
    ds_root = tmp_path / "ds"
    trn_dir = generate_split_v2(cfg, "training", root_dir=ds_root, limit=4)
    generate_split_v2(cfg, "validation", root_dir=ds_root, limit=2)

    packed_path = pack_split_directory(trn_dir, force=True)
    pack_split_directory(ds_root / "D05" / "validation", force=True)
    assert packed_path.exists()

    raw_ds = GeoV2Dataset(trn_dir, in_channels=3, point_sigma=2.5)
    packed_ds = PackedGeoV2Dataset(packed_path, in_channels=3, point_sigma=2.5, randomize_feed=False)
    assert len(packed_ds) == len(raw_ds)

    s_raw = raw_ds[0]
    s_pk = packed_ds[0]
    assert torch.allclose(s_raw["image"], s_pk["image"])
    assert torch.allclose(s_raw["point_heatmap"], s_pk["point_heatmap"])
    assert torch.allclose(s_raw["line_mask"], s_pk["line_mask"])
    assert torch.allclose(s_raw["endpoint_heatmap"], s_pk["endpoint_heatmap"])
    assert s_raw["active_heads"] == s_pk["active_heads"]

    # Balanced sampler test
    sampler = _build_balanced_sampler([2, 10])
    assert sampler is not None
    assert len(sampler) == 12

    # End-to-end training with packed.pt + randomized feed
    exp_dir = tmp_path / "exp_packed"
    cfg["dataset"] = {
        "name": "d05_packed",
        "stage": "M03",
        "root_dir": str(ds_root / "D05"),
        "resolution": cfg["resolution"],
        "geometry": {"type": "mixed_primitives"},
    }
    cfg["experiment"] = {
        "id": "d05_packed_test",
        "stage": "M03",
        "hypothesis": "packed + random feed",
        "seed": 111,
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
        "use_packed": True,
        "randomize_feed": True,
        "balanced_sampling": True,
        "num_workers": 0,
        "deterministic": True,
    }
    cfg["evaluation"] = {"confidence_threshold": 0.35, "tolerance_px": 2.0, "min_peak_distance": 5}

    report = train_v2_multihead(cfg)
    assert report["status"] == "completed"
    assert "packed=True" in (exp_dir / "train.log").read_text(encoding="utf-8")
    assert "randomize=True" in (exp_dir / "train.log").read_text(encoding="utf-8")
