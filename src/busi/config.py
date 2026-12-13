"""Configurarea centrală a proiectului.

Toate căile și hiperparametrii sunt într-un singur loc, ca să fie ușor de modificat
și ca rezultatele să fie reproductibile (același SEED => aceleași rezultate).
Orice valoare poate fi suprascrisă cu o variabilă de mediu (ex: BUSI_EPOCHS_TL=5).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Ordinea claselor = ordinea severității. Indicele e eticheta numerică folosită de model.
CLASSES: list[str] = ["normal", "benign", "malignant"]
CLASSES_RO: dict[str, str] = {"normal": "Normal", "benign": "Benign", "malignant": "Malign"}

# Statisticile ImageNet: modelele pre-antrenate se așteaptă la imagini normalizate astfel.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

KAGGLE_DATASET = "aryashah2k/breast-ultrasound-images-dataset"
MODEL_NAMES: list[str] = ["CNN simplu", "ResNet18", "EfficientNet-B0"]


def _load_settings_file(path: Path) -> None:
    """Citește settings.env (linii CHEIE=VALOARE) în variabilele de mediu.

    Nu suprascrie variabilele deja setate în terminal, deci acestea au prioritate:
    cod (implicit) < settings.env < variabilă de mediu.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        os.environ.setdefault(key, value.strip('"').strip("'"))


_load_settings_file(Path(os.getenv("BUSI_SETTINGS_FILE", str(PROJECT_ROOT / "settings.env"))))


def _env(name: str, default):
    value = os.getenv(f"BUSI_{name}")
    if value is None:
        return default
    if isinstance(default, bool):
        return value.lower() in {"1", "true", "yes"}
    return type(default)(value)


@dataclass
class Config:
    seed: int = field(default_factory=lambda: _env("SEED", 42))
    img_size: int = field(default_factory=lambda: _env("IMG_SIZE", 224))
    batch_size: int = field(default_factory=lambda: _env("BATCH_SIZE", 32))
    epochs_cnn: int = field(default_factory=lambda: _env("EPOCHS_CNN", 30))
    epochs_tl: int = field(default_factory=lambda: _env("EPOCHS_TL", 15))
    lr_cnn: float = field(default_factory=lambda: _env("LR_CNN", 1e-3))
    lr_tl: float = field(default_factory=lambda: _env("LR_TL", 3e-4))
    pretrained: bool = field(default_factory=lambda: _env("PRETRAINED", True))
    val_size: float = 0.15
    test_size: float = 0.15
    num_workers: int = field(default_factory=lambda: _env("NUM_WORKERS", 0))

    data_dir: Path = field(
        default_factory=lambda: Path(_env("DATA_DIR", str(PROJECT_ROOT / "data")))
    )
    artifacts_dir: Path = field(
        default_factory=lambda: Path(_env("ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts")))
    )
    reports_dir: Path = field(
        default_factory=lambda: Path(_env("REPORTS_DIR", str(PROJECT_ROOT / "reports")))
    )

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    def make_dirs(self) -> None:
        for d in (self.data_dir, self.artifacts_dir, self.reports_dir, self.figures_dir):
            d.mkdir(parents=True, exist_ok=True)
