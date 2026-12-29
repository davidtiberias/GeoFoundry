"""CLI to run Stage 01 training experiments."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train import train_stage_01
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoTrainer — Stage 01 Training")
    parser.add_argument("--config", type=str, default="configs/stage_01.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    report = train_stage_01(config)
    print(f"Training complete. Best val localization error: {report['best_val_localization_error_px']:.4f} px")


if __name__ == "__main__":
    main()
