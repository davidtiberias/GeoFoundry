"""Independent checkpoint-driven GeometryPredictor for PointDetector and MultiHeadGeoDetector."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch

from src.geometry.point import extract_multi_peaks, extract_peak_coordinate
from src.models.multi_head_detector import MultiHeadGeoDetector
from src.models.point_detector import PointDetector


def _resolve_device(device: str) -> str:
    req = str(device).lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return req


def inspect_checkpoint_architecture(state: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Infer architecture flags and channel dimensions directly from state_dict tensors."""
    is_multi_head = any(k.startswith("line_head.") for k in state.keys())
    first_w = state.get("encoder.net.0.weight")
    in_channels: Optional[int] = None
    base_channels: Optional[int] = None
    if first_w is not None and first_w.ndim == 4:
        base_channels = int(first_w.shape[0])
        in_channels = int(first_w.shape[1])
    return {
        "is_multi_head": is_multi_head,
        "in_channels": in_channels,
        "base_channels": base_channels,
    }


class GeometryPredictor:
    """Runs preprocessing, model inference, and postprocessing without modifying weights."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: str = "auto",
        in_channels: Optional[int] = None,
        base_channels: Optional[int] = None,
        input_size: int = 128,
        confidence_threshold: float = 0.3,
        line_threshold: float = 0.5,
        multi_point: Optional[bool] = None,
        min_peak_distance: int = 5,
        max_peaks: int = 50,
    ) -> None:
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        self.device = _resolve_device(device)
        self.input_size = int(input_size)
        self.confidence_threshold = float(confidence_threshold)
        self.line_threshold = float(line_threshold)
        self.min_peak_distance = int(min_peak_distance)
        self.max_peaks = int(max_peaks)

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        arch = inspect_checkpoint_architecture(state)

        self.is_multi_head = bool(arch["is_multi_head"])
        self.in_channels = int(arch["in_channels"] if arch["in_channels"] is not None else (in_channels or 1))
        self.base_channels = int(arch["base_channels"] if arch["base_channels"] is not None else (base_channels or 16))
        self.multi_point = self.is_multi_head if multi_point is None else bool(multi_point)

        if self.is_multi_head:
            self.model: torch.nn.Module = MultiHeadGeoDetector(
                in_channels=self.in_channels, base_channels=self.base_channels
            )
        else:
            self.model = PointDetector(in_channels=self.in_channels, base_channels=self.base_channels)

        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    def preprocess(self, image: Union[str, Path, Image.Image]) -> torch.Tensor:
        """Convert PIL Image or path into normalized inverted tensor (1, C, H, W)."""
        mode = "RGB" if self.in_channels == 3 else "L"
        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                img = opened.convert(mode)
        else:
            img = image.convert(mode)

        if img.size != (self.input_size, self.input_size):
            resample = getattr(Image, "Resampling", Image).LANCZOS
            img = img.resize((self.input_size, self.input_size), resample=resample)

        arr = np.asarray(img, dtype=np.float32) / 255.0
        if self.in_channels == 3:
            tensor = torch.from_numpy(1.0 - arr).permute(2, 0, 1).unsqueeze(0)
        else:
            tensor = torch.from_numpy(1.0 - arr).unsqueeze(0).unsqueeze(0)
        return tensor.to(self.device)

    @torch.no_grad()
    def predict(self, image: Union[str, Path, Image.Image]) -> Dict[str, Any]:
        """Run inference and return raw heatmaps + unified prediction schema."""
        tensor = self.preprocess(image)
        if self.is_multi_head:
            out = self.model(tensor)
            heatmap = out["point_heatmap"].squeeze(0).squeeze(0).cpu().numpy()
            line_mask = out["line_mask"].squeeze(0).squeeze(0).cpu().numpy()
            endpoint_hm = out["endpoint_heatmap"].squeeze(0).squeeze(0).cpu().numpy()
            res = self.postprocess(heatmap)
            res["line_mask"] = line_mask
            res["endpoint_heatmap"] = endpoint_hm
            res["line_active_pixels"] = int((line_mask >= self.line_threshold).sum())
            ep_peaks = extract_multi_peaks(
                endpoint_hm,
                threshold=self.confidence_threshold,
                min_distance=self.min_peak_distance,
                max_peaks=self.max_peaks,
            )
            res["endpoints"] = [
                {"id": idx, "x": round(x, 3), "y": round(y, 3), "confidence": round(conf, 4)}
                for idx, (x, y, conf) in enumerate(ep_peaks)
            ]
            res["architecture"] = "multi_head"
            return res

        heatmap = self.model(tensor).squeeze(0).squeeze(0).cpu().numpy()
        res = self.postprocess(heatmap)
        res["architecture"] = "point_only"
        return res

    def postprocess(self, heatmap: np.ndarray) -> Dict[str, Any]:
        """Extract predicted coordinates and confidence in unified prediction schema."""
        if self.multi_point:
            peaks: List[Tuple[float, float, float]] = extract_multi_peaks(
                heatmap,
                threshold=self.confidence_threshold,
                min_distance=self.min_peak_distance,
                max_peaks=self.max_peaks,
            )
            points = [
                {"id": idx, "x": round(x, 3), "y": round(y, 3), "confidence": round(conf, 4)}
                for idx, (x, y, conf) in enumerate(peaks)
            ]
            top_peak = (
                {"x": peaks[0][0], "y": peaks[0][1], "confidence": peaks[0][2]}
                if peaks
                else {"x": 0.0, "y": 0.0, "confidence": 0.0}
            )
        else:
            x, y, conf = extract_peak_coordinate(heatmap)
            points = []
            if conf >= self.confidence_threshold:
                points.append({"id": 0, "x": round(x, 3), "y": round(y, 3), "confidence": round(conf, 4)})
            top_peak = {"x": x, "y": y, "confidence": conf}

        return {
            "stage": 1,
            "points": points,
            "connections": [],
            "curves": [],
            "raw_peak": top_peak,
            "heatmap": heatmap,
        }
