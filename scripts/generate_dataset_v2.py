"""CLI for GeoGenerator v2 — generates, validates, summarizes, and previews D01-D08."""

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.v2_generator import (
    build_annotation_v2,
    generate_sample_spec_v2,
    save_manifest_v2,
    save_split_summary_v2,
)
from src.data.v2_renderer import render_sample_v2
from src.data.v2_validator import check_seed_disjointness, validate_sample_v2, validate_split_v2
from src.utils.config import load_config
from src.utils.logging import get_logger


def save_v2_contact_sheet(split_dir: Path, output_path: Path, max_samples: int = 25) -> Path:
    """Render a grid preview overlaying points (+), lines (dashed), and intersections (x)."""
    manifest_path = split_dir / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    entries = manifest["samples"][:max_samples]
    n = len(entries)
    if n == 0:
        raise ValueError(f"No samples in {split_dir}")

    cols = min(5, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    axes_arr = np.atleast_1d(axes).ravel()
    for ax in axes_arr:
        ax.axis("off")

    for idx, entry in enumerate(entries):
        with Image.open(split_dir / entry["image"]) as img:
            arr = np.asarray(img)
        with (split_dir / entry["annotation"]).open("r", encoding="utf-8") as f:
            ann = json.load(f)

        ax = axes_arr[idx]
        ax.imshow(arr, cmap=None if arr.ndim == 3 else "gray", vmin=0, vmax=255)
        for ln in ann["geometry"].get("lines", []):
            ax.plot([ln["x1"], ln["x2"]], [ln["y1"], ln["y2"]], color="cyan", linestyle="--", linewidth=0.9)
            ax.scatter([ln["x1"], ln["x2"]], [ln["y1"], ln["y2"]], c="dodgerblue", s=10, marker="o")
        for pt in ann["geometry"].get("points", []):
            ax.scatter([pt["x"]], [pt["y"]], c="lime", s=28, marker="+", linewidths=1.1)
        for rel in ann["geometry"].get("relationships", []):
            cp = rel.get("contact_point")
            if cp is not None:
                ax.scatter([cp[0]], [cp[1]], c="red", s=26, marker="x", linewidths=1.0)
        ax.set_title(entry["sample_id"], fontsize=7)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def generate_split_v2(
    cfg: dict,
    split_name: str,
    root_dir: Path,
    limit: Optional[int] = None,
) -> Path:
    """Generate, validate, and summarize one v2 dataset split."""
    col_cfg = cfg["collection"]
    config_id = str(col_cfg["config_id"])
    collection = str(col_cfg["name"])
    split_cfg = cfg["splits"][split_name]
    count = int(split_cfg["count"])
    if limit is not None:
        count = min(count, int(limit))
    seed_base = int(split_cfg["seed_base"])

    split_dir = root_dir / config_id / split_name
    (split_dir / "images").mkdir(parents=True, exist_ok=True)
    (split_dir / "annotations").mkdir(parents=True, exist_ok=True)

    split_codes = {"training": "trn", "validation": "val", "testing": "tst"}
    prefix = f"{config_id.lower()}_{split_codes.get(split_name, split_name[:3])}"
    entries: List[Dict] = []
    annotations: List[Dict] = []

    for i in range(count):
        sample_id = f"{prefix}_{i:06d}"
        sample_seed = seed_base + i

        spec = generate_sample_spec_v2(sample_id, cfg, split=split_name, sample_seed=sample_seed)
        img = render_sample_v2(spec)
        rel_img = f"images/{sample_id}.png"
        rel_ann = f"annotations/{sample_id}.json"
        ann = build_annotation_v2(spec, relative_image_path=rel_img)

        errs = validate_sample_v2(img, ann, cfg=cfg)
        if errs:
            raise ValueError(f"Generated invalid v2 sample {sample_id}: {errs}")

        img.save(split_dir / rel_img, format="PNG")
        with (split_dir / rel_ann).open("w", encoding="utf-8") as af:
            json.dump(ann, af, indent=2)

        rel_types = sorted({r["type"] for r in ann["geometry"]["relationships"]}) or ["independent"]
        entries.append(
            {
                "sample_id": sample_id,
                "image": rel_img,
                "annotation": rel_ann,
                "point_count": ann["targets"]["point_count"],
                "line_count": ann["targets"]["line_count"],
                "relationship_types": rel_types,
            }
        )
        annotations.append(ann)

    save_manifest_v2(
        split_dir=split_dir,
        collection=collection,
        config_id=config_id,
        split=split_name,
        seed_base=seed_base,
        seed_end=seed_base + max(0, count - 1),
        entries=entries,
    )
    save_split_summary_v2(split_dir, annotations)
    return split_dir


def run_config(cfg_path: Path, limit: Optional[int], contact_sheet: bool, validate_only: bool) -> None:
    logger = get_logger("GeoGeneratorV2")
    cfg = load_config(cfg_path)
    root_dir = Path(cfg["collection"]["root_dir"])
    config_id = str(cfg["collection"]["config_id"])
    split_dirs: Dict[str, Path] = {}

    for split_name in cfg["splits"].keys():
        split_dir = root_dir / config_id / split_name
        if not validate_only:
            logger.info("[%s] Generating %s split...", config_id, split_name)
            split_dir = generate_split_v2(cfg, split_name, root_dir, limit=limit)
        report = validate_split_v2(split_dir, cfg=cfg)
        if not report["passed"]:
            raise RuntimeError(f"Validation failed for {config_id}/{split_name}: {report}")
        logger.info(
            "[%s] Validated %s: %d/%d passed (%d unique seeds).",
            config_id,
            split_name,
            report["valid_samples"],
            report["total_samples"],
            report["unique_seeds"],
        )
        split_dirs[split_name] = split_dir

        if contact_sheet and split_name == "training":
            out_png = root_dir / config_id / f"{split_name}_contact_sheet.png"
            save_v2_contact_sheet(split_dir, out_png)
            logger.info("[%s] Saved contact sheet: %s", config_id, out_png)

    seed_errs = check_seed_disjointness(split_dirs)
    if seed_errs:
        raise RuntimeError(f"Cross-split seed collision in {config_id}: {seed_errs}")


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoGenerator v2 — D01-D08 Dataset Generator")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=str, help="Path to a single v2 YAML config (e.g. configs/v2/D05.yaml)")
    group.add_argument("--all", action="store_true", help="Run all configs/v2/D01.yaml .. D08.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Cap samples per split (for quick tests)")
    parser.add_argument("--contact-sheet", action="store_true", help="Save training contact sheet PNG")
    parser.add_argument("--validate-only", action="store_true", help="Validate existing splits without generating")
    args = parser.parse_args()

    if args.all:
        paths = sorted((PROJECT_ROOT / "configs" / "v2").glob("D*.yaml"))
    else:
        paths = [Path(args.config)]

    for p in paths:
        run_config(p, limit=args.limit, contact_sheet=args.contact_sheet, validate_only=args.validate_only)


if __name__ == "__main__":
    main()
