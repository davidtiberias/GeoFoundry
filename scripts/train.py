"""CLI to run or resume Stage 01 / 01B training experiments."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train import train_stage_01
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoTrainer — Stage 01 / 01B Training")
    parser.add_argument("--config", type=str, default="configs/stage_01.yaml")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from <output_dir>/checkpoints/last_checkpoint.pt",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Explicit checkpoint path to resume training from",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    resume_path = None
    if args.resume_from:
        resume_path = Path(args.resume_from)
    elif args.resume:
        resume_path = Path(config["experiment"]["output_dir"]) / "checkpoints" / "last_checkpoint.pt"

    report = train_stage_01(config, resume_from=resume_path)
    print(
        f"Training {report.get('status', 'done')}. "
        f"Best val localization error: {report['best_val_localization_error_px']:.4f} px"
    )


if __name__ == "__main__":
    main()
