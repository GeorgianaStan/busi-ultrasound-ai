import numpy as np
import pytest
import torch

from busi.config import CLASSES, MODEL_NAMES
from busi.evaluate import compute_metrics
from busi.gradcam import GradCAM, overlay, peak_in_mask
from busi.models import build_model, gradcam_layer


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_output_shape(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, len(CLASSES))


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("VGG999")


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_gradcam_heatmap_is_valid(name):
    model = build_model(name, pretrained=False).eval()
    cam_tool = GradCAM(model, gradcam_layer(model, name))
    cam, idx = cam_tool(torch.randn(1, 3, 64, 64))
    cam_tool.remove()
    assert cam.shape == (64, 64)
    assert 0.0 <= cam.min() and cam.max() <= 1.0
    assert idx in range(len(CLASSES))


def test_overlay_and_pointing_game():
    from PIL import Image

    cam = np.zeros((32, 32))
    cam[10, 20] = 1.0
    mask = np.zeros((32, 32), bool)
    mask[8:12, 18:22] = True
    assert peak_in_mask(cam, mask)
    assert not peak_in_mask(cam, ~mask)
    assert overlay(Image.new("RGB", (50, 50)), cam).size == (32, 32)


def test_metrics_perfect_and_known_values():
    y = np.array([0, 1, 2, 2])
    perfect = np.eye(3)[y]
    m = compute_metrics(y, perfect)
    assert m["accuracy"] == m["f1_macro"] == m["recall_malignant"] == 1.0

    probs = np.eye(3)[[0, 1, 1, 2]]  # un caz malign ratat
    m = compute_metrics(y, probs)
    assert m["accuracy"] == 0.75
    assert m["recall_malignant"] == 0.5
