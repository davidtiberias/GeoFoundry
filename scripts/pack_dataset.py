"""CLI to pack v2 dataset splits (PNG + JSON) into fast single-file packed.pt archives."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.packed_dataset import pack_split_directory
from src.utils.config import load_config
from src.utils.logging import get_logger


def pack_dataset_root(root_dir: Path, splits: list, force: bool, logger) -> None:
    for split in splits:
        split_dir = root_dir / split
        if not (split_dir / "manifest.json").exists():
            continue
        out_path = pack_split_directory(split_dir, force=force)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        logger.info("Packed %s -> %s (%.2f MB)", split_dir, out_path, size_mb)


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoFoundry — Pack Datasets into packed.pt")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=str, help="Single v2 YAML config (e.g. configs/v2/D02.yaml)")
    group.add_argument("--all", action="store_true", help="Pack all generated splits under datasets/generated/geofoundry_v2_001")
    parser.add_argument("--splits", nargs="+", default=["training", "validation", "testing"])
    parser.add_argument("--force", action="store_true", help="Overwrite existing packed.pt files")
    args = parser.parse_args()

    logger = get_logger("GeoPacker")
    if args.all:
        base = PROJECT_ROOT / "datasets" / "generated" / "geofoundry_v2_001"
        if not base.exists():
            raise FileNotFoundError(f"Collection root not found: {base}")
        for child in sorted(base.iterdir()):
            if child.is_dir():
                pack_dataset_root(child, args.splits, args.force, logger)
    else:
        cfg = load_config(args.config)
        if "collection" in cfg:
            root = Path(cfg["collection"]["root_dir"]) / str(cfg["collection"]["config_id"])
            pack_dataset_root(root, args.splits, args.force, logger)
        elif cfg.get("dataset", {}).get("dataset_roots"):
            for r in cfg["dataset"]["dataset_roots"]:
                pack_dataset_root(Path(r), args.splits, args.force, logger)
        else:
            pack_dataset_root(Path(cfg["dataset"]["root_dir"]), args.splits, args.force, logger)


if __name__ == "__main__":
    main()
