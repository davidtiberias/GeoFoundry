"""Tests for GeoGenerator dataset creation, validation, and PyTorch Dataset loading."""

from pathlib import Path

from scripts.generate_dataset import generate_split
from src.data.dataset import GeoPointDataset
from src.data.validator import validate_split_directory
from src.utils.config import load_config


def test_generate_validate_and_load_split(tmp_path: Path):
    ds_cfg = {
        "name": "single_point_test",
        "stage": 1,
        "resolution": {"width": 128, "height": 128},
        "geometry": {
            "type": "point",
            "count": 1,
            "position": {"random": True, "margin": 8, "subpixel": True},
            "radius": {"min": 1.0, "max": 4.0},
        },
        "rendering": {
            "background": 255,
            "foreground": {"min": 0, "max": 40},
            "antialiasing": True,
            "supersampling": 4,
        },
    }

    split_dir = generate_split(
        split_name="training",
        count=6,
        base_seed=100000,
        dataset_cfg=ds_cfg,
        root_dir=tmp_path,
    )

    report = validate_split_directory(split_dir, expected_count=1)
    assert report["passed"] is True
    assert report["valid_samples"] == 6

    dataset = GeoPointDataset(split_dir, heatmap_sigma=2.5)
    assert len(dataset) == 6

    sample = dataset[0]
    assert sample["image"].shape == (1, 128, 128)
    assert sample["target_heatmap"].shape == (1, 128, 128)
    assert sample["gt_points"].shape == (1, 2)
    assert float(sample["target_heatmap"].max()) > 0.8
