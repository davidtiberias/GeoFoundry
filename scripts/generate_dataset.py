"""CLI to generate, validate, and summarize Stage 01 synthetic datasets."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.annotation_writer import build_annotation, save_annotation, save_manifest
from src.data.augmentation import apply_augmentation
from src.data.geometry_factory import generate_single_point_spec
from src.data.renderer import render_geometry
from src.data.validator import validate_sample, validate_split_directory
from src.utils.config import load_config
from src.utils.logging import get_logger


def generate_split(
    split_name: str,
    count: int,
    base_seed: int,
    dataset_cfg: dict,
    root_dir: Path,
) -> Path:
    """Generate and validate one dataset split (training, validation, or testing)."""
    split_dir = root_dir / split_name
    images_dir = split_dir / "images"
    ann_dir = split_dir / "annotations"
    images_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    prefix = f"s{int(dataset_cfg['stage']):02d}_{split_name[:3]}"

    for i in range(count):
        sample_id = f"{prefix}_{i:06d}"
        sample_seed = base_seed + i

        spec = generate_single_point_spec(sample_id, dataset_cfg, sample_seed)
        img = render_geometry(spec, dataset_cfg["rendering"])
        img = apply_augmentation(img, dataset_cfg.get("augmentation", {}), sample_seed)

        rel_img = f"images/{sample_id}.png"
        rel_ann = f"annotations/{sample_id}.json"
        ann = build_annotation(spec, rel_img, dataset_cfg["rendering"])

        errs = validate_sample(img, ann, expected_count=int(dataset_cfg["geometry"]["count"]))
        if errs:
            raise ValueError(f"Generated invalid sample {sample_id}: {errs}")

        img.save(split_dir / rel_img, format="PNG")
        save_annotation(ann, split_dir / rel_ann)
        entries.append({"sample_id": sample_id, "image": rel_img, "annotation": rel_ann})

    save_manifest(
        split_dir=split_dir,
        dataset_name=dataset_cfg["name"],
        stage=int(dataset_cfg["stage"]),
        split=split_name,
        entries=entries,
    )
    return split_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoGenerator — Synthetic Dataset Generator")
    parser.add_argument("--config", type=str, default="configs/stage_01.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap per split for quick runs")
    args = parser.parse_args()

    logger = get_logger("GeoGenerator")
    cfg = load_config(args.config)
    ds_cfg = cfg["dataset"]
    root_dir = Path(ds_cfg["root_dir"])

    for split_name, count in ds_cfg["samples"].items():
        n = min(int(count), args.limit) if args.limit is not None else int(count)
        base_seed = int(ds_cfg["split_seeds"][split_name])
        logger.info("Generating %s split (%d samples, seed_base=%d)...", split_name, n, base_seed)
        split_dir = generate_split(split_name, n, base_seed, ds_cfg, root_dir)
        report = validate_split_directory(split_dir, expected_count=int(ds_cfg["geometry"]["count"]))
        if not report["passed"]:
            raise RuntimeError(f"Dataset validation failed for {split_name}: {report}")
        logger.info("Validated %s: %d/%d passed.", split_name, report["valid_samples"], report["total_samples"])


if __name__ == "__main__":
    main()
