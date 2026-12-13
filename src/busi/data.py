"""Date: descărcare, indexare, curățare, împărțire train/val/test și transformări.

Dataset: BUSI - Breast Ultrasound Images (Al-Dhabyani et al., Data in Brief, 2020).
Structura originală:  Dataset_BUSI_with_GT/<clasa>/<clasa> (N).png  +  <clasa> (N)_mask*.png
Atenție: măștile (conturul tumorii desenat de medici) stau în același folder cu imaginile.
Dacă nu le separăm, modelul s-ar antrena și pe măști -> rezultate false (data leakage).
"""
from __future__ import annotations

import glob
import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import CLASSES, IMAGENET_MEAN, IMAGENET_STD, KAGGLE_DATASET, Config


# --------------------------------------------------------------------------- descărcare
def find_dataset_root(path: Path) -> Path | None:
    """Caută folderul care conține subfolderele benign/malignant/normal."""
    for root, dirs, _ in os.walk(path):
        if set(CLASSES).issubset(set(dirs)):
            return Path(root)
    return None


def download_dataset(cfg: Config) -> Path:
    """Descarcă BUSI de pe Kaggle (public, nu necesită cont) în data/raw.

    Dacă datele există deja, nu le mai descarcă. Alternativ: descărcați manual arhiva
    de pe Kaggle și dezarhivați-o în data/raw.
    """
    raw = cfg.data_dir / "raw"
    existing = find_dataset_root(raw) if raw.exists() else None
    if existing:
        return existing
    import kagglehub  # import local: nu e necesar pentru API/teste

    cache_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    root = find_dataset_root(cache_path)
    if root is None:
        raise FileNotFoundError(f"Nu găsesc folderele {CLASSES} în {cache_path}")
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / root.name
    shutil.copytree(root, target, dirs_exist_ok=True)
    return target


# --------------------------------------------------------------------------- indexare
def load_union_mask(mask_paths: list[str], size: tuple[int, int]) -> np.ndarray:
    """Unește toate măștile unei imagini (unele au 2-3 tumori) într-o singură mască booleană."""
    mask = np.zeros((size[1], size[0]), dtype=bool)
    for mp in mask_paths:
        m = Image.open(mp).convert("L").resize(size, Image.NEAREST)
        mask |= np.asarray(m) > 127
    return mask


def build_index(root: Path) -> pd.DataFrame:
    """Construiește un tabel cu câte un rând per imagine + statistici folosite în EDA."""
    rows = []
    for label_id, cls in enumerate(CLASSES):
        for p in sorted(glob.glob(os.path.join(glob.escape(str(root)), cls, "*.png"))):
            name = os.path.basename(p)
            if "_mask" in name:  # măștile NU sunt imagini de antrenare
                continue
            masks = sorted(glob.glob(glob.escape(p[:-4]) + "_mask*.png"))
            raw_bytes = Path(p).read_bytes()
            with Image.open(p) as im:
                mode = im.mode
                gray = np.asarray(im.convert("L"), dtype=np.float32)
            h, w = gray.shape
            mask = load_union_mask(masks, (w, h)) if masks else np.zeros((h, w), bool)
            rows.append(
                {
                    "path": p,
                    "filename": name,
                    "label": cls,
                    "label_id": label_id,
                    "width": w,
                    "height": h,
                    "mode": mode,
                    "n_masks": len(masks),
                    "mean_intensity": float(gray.mean()),
                    "std_intensity": float(gray.std()),
                    "tumor_area_pct": float(mask.mean() * 100),
                    "md5": hashlib.md5(raw_bytes).hexdigest(),
                    "mask_paths": "|".join(masks),
                }
            )
    return pd.DataFrame(rows)


def clean_index(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Curățare: elimină duplicatele exacte (aceeași imagine de 2 ori).

    De ce: un duplicat care ajunge și în train și în test 'umflă' artificial scorul.
    Dacă o imagine apare cu etichete diferite, o eliminăm complet (etichetă nesigură).
    """
    report = {"initial": len(df)}
    conflicting = df.groupby("md5")["label"].nunique()
    conflicting = conflicting[conflicting > 1].index
    df = df[~df["md5"].isin(conflicting)]
    report["conflicting_labels_removed"] = int(len(conflicting))
    before = len(df)
    df = df.drop_duplicates("md5", keep="first")
    report["exact_duplicates_removed"] = int(before - len(df))
    report["final"] = len(df)
    return df.reset_index(drop=True), report


def split_index(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Împărțire stratificată 70/15/15 (fiecare set păstrează proporția claselor)."""
    train_df, temp_df = train_test_split(
        df, test_size=cfg.val_size + cfg.test_size, stratify=df["label"], random_state=cfg.seed
    )
    rel_test = cfg.test_size / (cfg.val_size + cfg.test_size)
    val_df, test_df = train_test_split(
        temp_df, test_size=rel_test, stratify=temp_df["label"], random_state=cfg.seed
    )
    df = df.copy()
    df["split"] = "train"
    df.loc[val_df.index, "split"] = "val"
    df.loc[test_df.index, "split"] = "test"
    return df


def prepare_index(cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Pasul complet: descarcă -> indexează -> curăță -> împarte; salvează data/index.csv."""
    import json

    cfg.make_dirs()
    index_path = cfg.data_dir / "index.csv"
    report_path = cfg.data_dir / "cleaning_report.json"
    if index_path.exists() and report_path.exists():
        return pd.read_csv(index_path), json.loads(report_path.read_text())
    root = download_dataset(cfg)
    df, report = clean_index(build_index(root))
    df = split_index(df, cfg)
    df.to_csv(index_path, index=False)
    report_path.write_text(json.dumps(report, indent=2))
    return df, report


# --------------------------------------------------------------------------- transformări
def get_transforms(img_size: int, train: bool) -> transforms.Compose:
    """Preprocesare.

    - Resize la aceeași dimensiune (rețelele cer intrare fixă)
    - ToTensor: pixelii 0-255 -> 0-1 (împărțire la 255)
    - Normalize cu media/deviația ImageNet (necesar pentru modelele pre-antrenate)
    - Augmentare DOAR la antrenare: flip, rotație mică, zoom, luminozitate/contrast.
      Simulează variațiile reale ale ecografelor și reduce overfitting-ul pe un set mic.
    """
    norm = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return transforms.Compose([transforms.Resize((img_size, img_size)), *norm])
    return transforms.Compose(
        [
            transforms.Resize((int(img_size * 1.1), int(img_size * 1.1))),
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            *norm,
        ]
    )


def load_rgb(path: str) -> Image.Image:
    """Ecografiile sunt alb-negru; le convertim în 3 canale pentru modelele ImageNet."""
    with Image.open(path) as im:
        return im.convert("RGB")


class BUSIDataset(Dataset):
    """Dataset PyTorch. Imaginile sunt ținute în memorie (sunt puține) -> antrenare rapidă."""

    def __init__(self, df: pd.DataFrame, transform, cache_size: int = 256):
        self.labels = df["label_id"].astype(int).tolist()
        self.paths = df["path"].tolist()
        self.transform = transform
        self.images = [load_rgb(p).resize((cache_size, cache_size)) for p in self.paths]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        return self.transform(self.images[i]), self.labels[i]


def make_loaders(df: pd.DataFrame, cfg: Config) -> dict[str, DataLoader]:
    loaders = {}
    for split in ("train", "val", "test"):
        part = df[df["split"] == split]
        ds = BUSIDataset(part, get_transforms(cfg.img_size, train=split == "train"))
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=split == "train",
            drop_last=split == "train" and len(ds) > cfg.batch_size,
            num_workers=cfg.num_workers,
        )
    return loaders


def class_weights(df: pd.DataFrame) -> torch.Tensor:
    """Ponderi invers proporționale cu frecvența clasei (clasele rare contează mai mult).

    Setul e dezechilibrat (benign >> normal), iar fără ponderi modelul ar favoriza 'benign'.
    """
    counts = df[df["split"] == "train"]["label_id"].value_counts().reindex(range(len(CLASSES)))
    counts = counts.fillna(1).to_numpy(dtype=np.float32)
    w = counts.sum() / (len(CLASSES) * counts)
    return torch.tensor(w, dtype=torch.float32)
