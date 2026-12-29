"""Independent checkpoint-driven GeometryPredictor for Stage 01+ inference."""

from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
from PIL import Image
import torch

from src.geometry.point import extract_peak_coordinate
from src.models.point_detector import PointDetector
from src.training.checkpoint import load_checkpoint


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
    ) -> None:
        self.device = device
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.model = PointDetector(in_channels=in_channels, base_channels=base_channels)
        load_checkpoint(Path(checkpoint_path), self.model, device=device)

    def preprocess(self, image: Union[str, Path, Image.Image]) -> torch.Tensor:
        """Convert PIL Image or path into normalized inverted grayscale tensor (1, 1, H, W)."""
        if isinstance(image, (str, Path)):
            img = Image.open(image).convert("L")
        else:
            img = image.convert("L")

        if img.size != (self.input_size, self.input_size):
            resample = getattr(Image, "Resampling", Image).LANCZOS
            img = img.resize((self.input_size, self.input_size), resample=resample)

        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(1.0 - arr).unsqueeze(0).unsqueeze(0)
        return tensor.to(self.device)

    @torch.no_grad()
    def predict(self, image: Union[str, Path, Image.Image]) -> Dict[str, Any]:
        """Run inference and return raw heatmap + unified prediction schema."""
        tensor = self.preprocess(image)
        heatmap_tensor = self.model(tensor)
        heatmap = heatmap_tensor.squeeze(0).squeeze(0).cpu().numpy()
        return self.postprocess(heatmap)

    def postprocess(self, heatmap: np.ndarray) -> Dict[str, Any]:
        """Extract predicted coordinates and confidence in unified prediction schema."""
        x, y, conf = extract_peak_coordinate(heatmap)
        points = []
        if conf >= self.confidence_threshold:
            points.append({"id": 0, "x": round(x, 3), "y": round(y, 3), "confidence": round(conf, 4)})

        return {
            "stage": 1,
            "points": points,
            "connections": [],
            "curves": [],
            "raw_peak": {"x": x, "y": y, "confidence": conf},
            "heatmap": heatmap,
        }
