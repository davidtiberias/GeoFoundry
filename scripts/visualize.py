"""CLI to generate dataset contact sheets for visual inspection."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.visualize import save_contact_sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoInspector — Dataset Contact Sheet")
    parser.add_argument("--dataset", type=str, required=True, help="Path to split directory")
    parser.add_argument("--output", type=str, required=True, help="Output PNG path")
    parser.add_argument("--max-samples", type=int, default=25)
    args = parser.parse_args()

    out = save_contact_sheet(Path(args.dataset), Path(args.output), max_samples=args.max_samples)
    print(f"Saved contact sheet to {out}")


if __name__ == "__main__":
    main()
