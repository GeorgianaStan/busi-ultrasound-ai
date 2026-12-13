"""Generează un set de date SINTETIC cu aceeași structură ca BUSI.

Folosit în testele automate și în pipeline-ul CI: GitHub Actions nu descarcă
setul real, dar verifică tot fluxul (indexare -> antrenare -> evaluare -> API) pe
imagini artificiale. NU se folosește pentru rezultatele proiectului.

    python scripts/make_synthetic_dataset.py --out data/synthetic --per-class 30
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CLASSES = ["normal", "benign", "malignant"]


def speckle_background(rng, w, h):
    base = rng.normal(110, 35, (h, w)).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(base).filter(ImageFilter.GaussianBlur(2))
    return img


def lesion(rng, w, h, cls):
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    cx, cy = rng.integers(w // 3, 2 * w // 3), rng.integers(h // 3, 2 * h // 3)
    r = rng.integers(min(w, h) // 10, min(w, h) // 5)
    if cls == "benign":  # formă ovală, regulată
        draw.ellipse([cx - r * 1.4, cy - r, cx + r * 1.4, cy + r], fill=255)
    else:  # formă neregulată, 'spiculată'
        angles = np.linspace(0, 2 * np.pi, 14, endpoint=False)
        radii = r * rng.uniform(0.6, 1.6, len(angles))
        pts = [(cx + rr * np.cos(a), cy + rr * np.sin(a))
               for a, rr in zip(angles, radii, strict=True)]
        draw.polygon(pts, fill=255)
    return mask


def make(out: Path, per_class: int, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root = out / "Dataset_BUSI_with_GT"
    for cls in CLASSES:
        d = root / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(1, per_class + 1):
            w, h = int(rng.integers(300, 600)), int(rng.integers(280, 520))
            img = speckle_background(rng, w, h)
            mask = lesion(rng, w, h, cls) if cls != "normal" else Image.new("L", (w, h), 0)
            dark = Image.new("L", (w, h), 35 if cls == "malignant" else 60)
            img = Image.composite(dark, img, mask.filter(ImageFilter.GaussianBlur(3)))
            img.save(d / f"{cls} ({i}).png")
            mask.save(d / f"{cls} ({i})_mask.png")
    # un duplicat intenționat, ca să testăm curățarea datelor
    dup = root / "benign" / f"benign ({per_class + 1}).png"
    dup.write_bytes((root / "benign" / "benign (1).png").read_bytes())
    (root / "benign" / f"benign ({per_class + 1})_mask.png").write_bytes(
        (root / "benign" / "benign (1)_mask.png").read_bytes()
    )
    return root


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--per-class", type=int, default=30)
    a = p.parse_args()
    print(make(Path(a.out), a.per_class))
