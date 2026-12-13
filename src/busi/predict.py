"""Inferență: încarcă modelul final salvat și face predicții pe o imagine nouă.

Folosit de API, interfața web și teste. Modelul final poate fi un singur model
sau un ensemble (media probabilităților mai multor modele).
"""
from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import CLASSES, CLASSES_RO
from .data import get_transforms
from .gradcam import GradCAM, overlay
from .models import build_model, gradcam_layer


class Predictor:
    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = Path(artifacts_dir)
        meta_path = self.artifacts_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Lipsește {meta_path}. Rulați întâi antrenarea: `make train`."
            )
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.img_size = int(self.metadata["img_size"])
        self.transform = get_transforms(self.img_size, train=False)
        self.members: list[tuple[str, torch.nn.Module]] = []
        for name in self.metadata["final_model"]["members"]:
            model = build_model(name, pretrained=False)
            file = self.artifacts_dir / self.metadata["models"][name]["file"]
            model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
            model.eval()
            self.members.append((name, model))

    @property
    def model_name(self) -> str:
        return self.metadata["final_model"]["name"]

    def _tensor(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image.convert("RGB")).unsqueeze(0)

    @torch.no_grad()
    def probabilities(self, image: Image.Image) -> np.ndarray:
        x = self._tensor(image)
        probs = [torch.softmax(m(x), 1)[0].numpy() for _, m in self.members]
        return np.mean(probs, axis=0)

    def explain(self, image: Image.Image, class_idx: int) -> Image.Image:
        """Grad-CAM pe primul model din ensemble (cel mai performant)."""
        name, model = self.members[0]
        cam_tool = GradCAM(model, gradcam_layer(model, name))
        try:
            cam, _ = cam_tool(self._tensor(image), class_idx)
        finally:
            cam_tool.remove()
        return overlay(image.convert("RGB").resize((self.img_size, self.img_size)), cam)

    def predict(self, image: Image.Image, with_gradcam: bool = True) -> dict:
        start = time.perf_counter()
        probs = self.probabilities(image)
        idx = int(probs.argmax())
        result = {
            "label": CLASSES[idx],
            "label_ro": CLASSES_RO[CLASSES[idx]],
            "confidence": float(probs[idx]),
            "probabilities": {c: float(p) for c, p in zip(CLASSES, probs, strict=False)},
            "model": self.model_name,
        }
        if with_gradcam:
            buf = io.BytesIO()
            self.explain(image, idx).save(buf, format="PNG")
            result["gradcam_png_base64"] = base64.b64encode(buf.getvalue()).decode()
        result["inference_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return result
