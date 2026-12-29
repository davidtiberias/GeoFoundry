"""CLI to promote a validated experiment checkpoint into models/approved/."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.registry import promote_model


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoFoundry — Promote Validated Model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--name", type=str, required=True, help="Approved model name (e.g. geo_point_detector_v001)")
    parser.add_argument("--stage", type=str, required=True, help="Stage label (e.g. stage_01/single_point)")
    parser.add_argument("--experiment-id", type=str, required=True, help="Source experiment ID")
    parser.add_argument("--eval-report", type=str, default=None, help="Optional eval_testing.json path")
    parser.add_argument("--approved-dir", type=str, default="models/approved")
    args = parser.parse_args()

    entry = promote_model(
        checkpoint_path=Path(args.checkpoint),
        approved_dir=Path(args.approved_dir),
        model_name=args.name,
        stage=args.stage,
        experiment_id=args.experiment_id,
        eval_report_path=Path(args.eval_report) if args.eval_report else None,
    )
    print(f"Promoted {entry['file']} -> {args.approved_dir}")


if __name__ == "__main__":
    main()
