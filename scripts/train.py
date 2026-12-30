"""CLI to run, resume, or fine-tune Stage 01 / 01B / v2 point training experiments."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train import normalize_training_config, train_stage_01
from src.training.train_v2 import train_v2_multihead
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoTrainer — GeoFoundry Training")
    parser.add_argument("--config", type=str, default="configs/v2/D02.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override total target epochs")
    parser.add_argument("--device", type=str, default=None, help="Override device: auto, cuda, or cpu")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--weight-decay", type=float, default=None, help="Override weight decay")
    parser.add_argument("--keep-best-k", type=int, default=None, help="Override number of best checkpoints to retain")
    parser.add_argument("--base-channels", type=int, default=None, help="Override CNN base channel count")
    parser.add_argument("--heatmap-sigma", type=float, default=None, help="Override target Gaussian heatmap sigma")
    parser.add_argument("--conf-threshold", type=float, default=None, help="Override evaluation confidence threshold")
    parser.add_argument("--tolerance-px", type=float, default=None, help="Override evaluation tolerance in pixels")
    parser.add_argument("--min-peak-distance", type=int, default=None, help="Override NMS min peak distance")
    parser.add_argument("--deterministic", type=str, default=None, choices=["true", "false"], help="Override determinism")
    parser.add_argument("--randomize-feed", type=str, default=None, choices=["true", "false"], help="Random flips/rot90/photometric feed")
    parser.add_argument("--use-packed", type=str, default=None, choices=["true", "false"], help="Use packed.pt when present")
    parser.add_argument("--balanced-sampling", type=str, default=None, choices=["true", "false"], help="Balance sampling across multi-dataset roots")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume same experiment from <output_dir>/checkpoints/last_checkpoint.pt",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Explicit checkpoint path to resume training state (epoch + optimizer) from",
    )
    parser.add_argument(
        "--multi-head",
        action="store_true",
        help="Force MultiHeadGeoDetector (automatically enabled for configs with lines enabled)",
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Transfer weights from another dataset's checkpoint (e.g. D01 -> D02) starting at epoch 1",
    )
    args = parser.parse_args()

    config = normalize_training_config(load_config(args.config))
    if args.epochs is not None:
        config["training"]["epochs"] = int(args.epochs)
    if args.device is not None:
        config["training"]["device"] = str(args.device)
    if args.batch_size is not None:
        config["training"]["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        config["training"]["learning_rate"] = float(args.lr)
    if args.weight_decay is not None:
        config["training"]["weight_decay"] = float(args.weight_decay)
    if args.keep_best_k is not None:
        config["training"]["keep_best_k"] = int(args.keep_best_k)
    if args.base_channels is not None:
        config["model"]["base_channels"] = int(args.base_channels)
    if args.heatmap_sigma is not None:
        config["model"]["heatmap_sigma"] = float(args.heatmap_sigma)
    if args.conf_threshold is not None:
        config["evaluation"]["confidence_threshold"] = float(args.conf_threshold)
    if args.tolerance_px is not None:
        config["evaluation"]["tolerance_px"] = float(args.tolerance_px)
    if args.min_peak_distance is not None:
        config["evaluation"]["min_peak_distance"] = int(args.min_peak_distance)
    if args.deterministic is not None:
        config["training"]["deterministic"] = args.deterministic == "true"
    if args.randomize_feed is not None:
        config["training"]["randomize_feed"] = args.randomize_feed == "true"
    if args.use_packed is not None:
        config["training"]["use_packed"] = args.use_packed == "true"
    if args.balanced_sampling is not None:
        config["training"]["balanced_sampling"] = args.balanced_sampling == "true"

    resume_path = None
    if args.resume_from:
        resume_path = Path(args.resume_from)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    elif args.resume:
        ckpt_dir = Path(config["experiment"]["output_dir"]) / "checkpoints"
        for name in ("last_checkpoint.pt", "last.pt"):
            candidate = ckpt_dir / name
            if candidate.exists():
                resume_path = candidate
                break
        if resume_path is None:
            raise FileNotFoundError(f"No resumable checkpoint found in {ckpt_dir}")

    init_path = Path(args.init_from) if args.init_from else None
    if init_path is not None and not init_path.exists():
        raise FileNotFoundError(f"Init checkpoint not found: {init_path}")

    lines_enabled = bool(config.get("geometry", {}).get("lines", {}).get("enabled", False))
    is_replay = bool(config.get("dataset", {}).get("dataset_roots"))
    use_multihead = bool(args.multi_head or lines_enabled or is_replay)

    if use_multihead:
        report = train_v2_multihead(config, resume_from=resume_path, init_from=init_path)
        print(
            f"Multi-head training {report.get('status', 'done')}. "
            f"Best val loss: {report['best_val_loss']:.6f}"
        )
    else:
        report = train_stage_01(config, resume_from=resume_path, init_from=init_path)
        print(
            f"Training {report.get('status', 'done')}. "
            f"Best val localization error: {report['best_val_localization_error_px']:.4f} px"
        )


if __name__ == "__main__":
    main()
