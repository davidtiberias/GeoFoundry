"""Independent checkpoint-driven GeometryPredictor for PointDetector and MultiHeadGeoDetector."""

from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
from PIL import Image
import torch

from src.geometry.point import extract_multi_peaks, extract_peak_coordinate
from src.models.multi_head_detector import MultiHeadGeoDetector
from src.models.point_detector import PointDetector


class GeometryPredictor:
    """Runs preprocessing, model inference, and postprocessing without modifying weights."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: str = "cpu",
        in_channels: int = 1,
        base_channels: int = 16,
        input_size: int = 128,
        confidence_threshold: float = 0.3,
        multi_point: bool = False,
        min_peak_distance: int = 5,
    ) -> None:
        self.device = device
        self.in_channels = int(in_channels)
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.multi_point = multi_point
        self.min_peak_distance = min_peak_distance

        ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        self.is_multi_head = any(k.startswith("line_head.") for k in state.keys())

        if self.is_multi_head:
            self.model: torch.nn.Module = MultiHeadGeoDetector(
                in_channels=self.in_channels, base_channels=base_channels
            )
        else:
            self.model = PointDetector(in_channels=self.in_channels, base_channels=base_channels)

        self.model.load_state_dict(state)
        self.model.to(device)
        self.model.eval()

    def preprocess(self, image: Union[str, Path, Image.Image]) -> torch.Tensor:
        """Convert PIL Image or path into normalized inverted tensor (1, C, H, W)."""
        mode = "RGB" if self.in_channels == 3 else "L"
        img = Image.open(image).convert(mode) if isinstance(image, (str, Path)) else image.convert(mode)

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
            return res

        heatmap = self.model(tensor).squeeze(0).squeeze(0).cpu().numpy()
        return self.postprocess(heatmap)

    def postprocess(self, heatmap: np.ndarray) -> Dict[str, Any]:
        """Extract predicted coordinates and confidence in unified prediction schema."""
        if self.multi_point:
            peaks = extract_multi_peaks(
                heatmap,
                threshold=self.confidence_threshold,
                min_distance=self.min_peak_distance,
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
