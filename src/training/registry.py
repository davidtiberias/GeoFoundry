"""Model promotion and approved-model registry management."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Dict, Optional


def promote_model(
    checkpoint_path: Path,
    approved_dir: Path,
    model_name: str,
    stage: str,
    experiment_id: str,
    eval_report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Copy a validated checkpoint into models/approved/ and record it in registry.json."""
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    eval_summary: Dict[str, Any] = {}
    if eval_report_path is not None:
        if not eval_report_path.exists():
            raise FileNotFoundError(f"Evaluation report not found: {eval_report_path}")
        with eval_report_path.open("r", encoding="utf-8") as f:
            eval_summary = json.load(f).get("summary", {})

    approved_dir = Path(approved_dir)
    approved_dir.mkdir(parents=True, exist_ok=True)
    target_filename = f"{model_name}.pt" if not model_name.endswith(".pt") else model_name
    target_path = approved_dir / target_filename
    shutil.copy2(ckpt, target_path)

    registry_path = approved_dir / "registry.json"
    if registry_path.exists():
        with registry_path.open("r", encoding="utf-8") as f:
            registry = json.load(f)
    else:
        registry = {"models": {}}

    entry = {
        "file": target_filename,
        "stage": stage,
        "experiment_id": experiment_id,
        "source_checkpoint": str(ckpt),
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "metrics": eval_summary,
    }
    registry["models"][target_filename] = entry

    tmp_path = registry_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    tmp_path.replace(registry_path)

    return entry
