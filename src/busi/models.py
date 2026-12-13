"""Cele 3 arhitecturi comparate în proiect.

1. CNN simplu   - construit de la zero; baseline ca să vedem cât ajută transfer learning.
2. ResNet18     - pre-antrenat pe ImageNet (1,2 mil. imagini); conexiuni reziduale, robust.
3. EfficientNet-B0 - pre-antrenat; foarte eficient (puțini parametri, acuratețe mare).

Transfer learning: rețeaua a învățat deja să recunoască margini, texturi și forme.
Noi înlocuim doar ultimul strat (1000 clase ImageNet -> 3 clase) și ajustăm fin
toată rețeaua pe ecografii. Cu doar ~550 imagini de antrenare, asta e esențial.
"""
from __future__ import annotations

import torch.nn as nn
from torchvision import models

from .config import CLASSES


class SimpleCNN(nn.Module):
    """4 blocuri Conv -> BatchNorm -> ReLU -> MaxPool, apoi Global Average Pooling + Dropout."""

    def __init__(self, n_classes: int = len(CLASSES)):
        super().__init__()

        def block(c_in: int, c_out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str, pretrained: bool = True, n_classes: int = len(CLASSES)) -> nn.Module:
    if name == "CNN simplu":
        return SimpleCNN(n_classes)
    if name == "ResNet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=weights)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n_classes))
        return m
    if name == "EfficientNet-B0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=weights)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
        return m
    raise ValueError(f"Model necunoscut: {name}")


def gradcam_layer(model: nn.Module, name: str) -> nn.Module:
    """Ultimul strat convoluțional: acolo Grad-CAM 'vede' ce regiuni au contat."""
    if name == "CNN simplu":
        return model.features[-1]
    if name == "ResNet18":
        return model.layer4[-1]
    if name == "EfficientNet-B0":
        return model.features[-1]
    raise ValueError(name)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")
