"""Grad-CAM: explică vizual ce zone din imagine au determinat decizia modelului.

Idee: luăm activările ultimului strat convoluțional și gradientul clasei prezise
față de ele. Media gradientului = cât de importantă e fiecare hartă de caracteristici.
Suma ponderată a hărților (doar valori pozitive) = heatmap-ul. Roșu = zonă importantă.
Într-un context medical, explicabilitatea e obligatorie: medicul trebuie să vadă DE CE.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image


class GradCAM:
    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handle = layer.register_forward_hook(self._hook)

    def _hook(self, _module, _inp, out):
        self.activations = out
        out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.gradients = grad

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(1).item())
            logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx

    def remove(self) -> None:
        self._handle.remove()


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Suprapune heatmap-ul (colormap 'jet') peste imaginea originală."""
    img = np.asarray(image.convert("RGB").resize(cam.shape[::-1]), dtype=np.float32) / 255
    heat = colormaps["jet"](cam)[..., :3]
    out = (1 - alpha) * img + alpha * heat
    return Image.fromarray((out * 255).clip(0, 255).astype(np.uint8))


def peak_in_mask(cam: np.ndarray, mask: np.ndarray) -> bool:
    """'Pointing game': punctul cel mai 'fierbinte' cade în interiorul tumorii?"""
    y, x = np.unravel_index(cam.argmax(), cam.shape)
    return bool(mask[y, x])
