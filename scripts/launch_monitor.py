"""CLI entrypoint to launch the native desktop GeoFoundry Training Monitor."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.monitor.app import launch_monitor


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoFoundry Native Desktop Training Monitor")
    parser.add_argument("--config", type=str, default="configs/stage_01.yaml")
    args = parser.parse_args()

    launch_monitor(project_root=PROJECT_ROOT, config_path=Path(args.config))


if __name__ == "__main__":
    main()
