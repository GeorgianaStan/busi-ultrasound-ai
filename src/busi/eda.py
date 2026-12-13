"""Explorarea datelor (EDA): grafice salvate în reports/figures + statistici sumare."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from PIL import Image  # noqa: E402

from .config import CLASSES, CLASSES_RO  # noqa: E402
from .data import get_transforms, load_rgb, load_union_mask  # noqa: E402
from .evaluate import PALETTE  # noqa: E402

sns.set_theme(style="whitegrid")
ORDER_RO = [CLASSES_RO[c] for c in CLASSES]
COLORS = [PALETTE[c] for c in CLASSES]


def _ro(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["clasa"] = pd.Categorical(df["label"].map(CLASSES_RO), ORDER_RO)
    return df


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def class_distribution(df, path):
    counts = _ro(df)["clasa"].value_counts().reindex(ORDER_RO)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    bars = a.bar(counts.index, counts.values, color=COLORS)
    a.bar_label(bars)
    a.set_title("Număr de imagini per clasă")
    b.pie(counts.values, labels=counts.index, colors=COLORS, autopct="%1.0f%%", startangle=90)
    b.set_title("Proporția claselor")
    _save(fig, path)


def sample_mosaic(df, path, per_class=6, seed=0):
    fig, axes = plt.subplots(len(CLASSES), per_class, figsize=(2.2 * per_class, 7))
    for r, cls in enumerate(CLASSES):
        part = df[df["label"] == cls]
        sample = part.sample(min(per_class, len(part)), random_state=seed)
        for c in range(per_class):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(sample):
                ax.imshow(load_rgb(sample.iloc[c]["path"]), cmap="gray")
        axes[r, 0].set_title(CLASSES_RO[cls], loc="left", fontsize=12, fontweight="bold")
    fig.suptitle("Exemple de ecografii din fiecare clasă")
    _save(fig, path)


def image_sizes(df, path):
    d = _ro(df)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    sns.scatterplot(data=d, x="width", y="height", hue="clasa", palette=COLORS, alpha=0.6, ax=a)
    a.set_title("Dimensiunea imaginilor (pixeli)")
    sns.histplot(data=d, x="width", hue="clasa", palette=COLORS, bins=30, ax=b, multiple="stack")
    b.set_title("Distribuția lățimii imaginilor")
    _save(fig, path)


def intensity_distribution(df, path):
    d = _ro(df)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    sns.kdeplot(data=d, x="mean_intensity", hue="clasa", palette=COLORS, fill=True, ax=a,
                common_norm=False)
    a.set_title("Luminozitatea medie a imaginii")
    sns.kdeplot(data=d, x="std_intensity", hue="clasa", palette=COLORS, fill=True, ax=b,
                common_norm=False)
    b.set_title("Contrastul (deviația standard a pixelilor)")
    _save(fig, path)


def mean_images(df, path, size=128):
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(12, 4))
    for ax, cls in zip(axes, CLASSES, strict=False):
        paths = df[df["label"] == cls]["path"]
        stack = [np.asarray(Image.open(p).convert("L").resize((size, size)), np.float32)
                 for p in paths]
        ax.imshow(np.mean(stack, 0), cmap="magma")
        ax.set_title(f"Imaginea medie - {CLASSES_RO[cls]}")
        ax.axis("off")
    _save(fig, path)


def mask_overlays(df, path, n=4, seed=1):
    tumors = df[(df["label"] != "normal") & (df["n_masks"] > 0)]
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6.4))
    for r, cls in enumerate(["benign", "malignant"]):
        part = tumors[tumors["label"] == cls]
        sample = part.sample(min(n, len(part)), random_state=seed)
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(sample):
                continue
            row = sample.iloc[c]
            img = load_rgb(row["path"])
            mask = load_union_mask(str(row["mask_paths"]).split("|"), img.size)
            ax.imshow(img)
            ax.contour(mask, levels=[0.5], colors="lime", linewidths=1.5)
        axes[r, 0].set_title(f"{CLASSES_RO[cls]} - conturul tumorii (de la medic)", loc="left")
    _save(fig, path)


def tumor_area(df, path):
    d = _ro(df[df["label"] != "normal"])
    d["clasa"] = d["clasa"].cat.remove_unused_categories()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    sns.boxplot(data=d, x="clasa", y="tumor_area_pct", hue="clasa", legend=False,
                palette=[PALETTE["benign"], PALETTE["malignant"]], ax=ax)
    ax.set_title("Cât din imagine ocupă tumora (%)")
    ax.set_ylabel("% din suprafața imaginii")
    ax.set_xlabel("")
    _save(fig, path)


def data_quality(df, cleaning: dict, path):
    d = _ro(df)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    ct = pd.crosstab(d["clasa"], d["n_masks"].clip(upper=3).astype(str).replace("3", "3+"))
    ct.plot(kind="bar", stacked=True, ax=a, colormap="viridis", rot=0)
    a.set_title("Număr de măști (tumori adnotate) per imagine")
    a.legend(title="măști")
    labels = ["Imagini inițiale", "Duplicate eliminate", "Etichete conflictuale", "Imagini finale"]
    vals = [cleaning.get("initial", len(df)), cleaning.get("exact_duplicates_removed", 0),
            cleaning.get("conflicting_labels_removed", 0), cleaning.get("final", len(df))]
    bars = b.barh(labels, vals, color=["#577590", "#f94144", "#f8961e", "#43aa8b"])
    b.bar_label(bars)
    b.invert_yaxis()
    b.set_title("Curățarea datelor")
    _save(fig, path)


def split_distribution(df, path):
    d = _ro(df)
    ct = pd.crosstab(d["split"], d["clasa"]).reindex(["train", "val", "test"])
    ax = ct.plot(kind="bar", stacked=True, color=COLORS, rot=0, figsize=(7, 4))
    for c in ax.containers:
        ax.bar_label(c, label_type="center", fontsize=8)
    ax.set_title("Împărțirea stratificată train / validare / test")
    ax.set_xlabel("")
    _save(ax.figure, path)


def augmentation_examples(df, path, img_size=224, n=5, seed=3):
    row = df[df["label"] == "malignant"].sample(1, random_state=seed).iloc[0]
    img = load_rgb(row["path"]).resize((256, 256))
    tf = get_transforms(img_size, train=True)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    fig, axes = plt.subplots(1, n + 1, figsize=(2.6 * (n + 1), 2.9))
    axes[0].imshow(img)
    axes[0].set_title("Original")
    for i in range(1, n + 1):
        t = tf(img).permute(1, 2, 0).numpy() * std + mean
        axes[i].imshow(t.clip(0, 1))
        axes[i].set_title(f"Augmentare {i}")
    for ax in axes:
        ax.axis("off")
    _save(fig, path)


def summary(df: pd.DataFrame, cleaning: dict) -> dict:
    counts = df["label"].value_counts().reindex(CLASSES).to_dict()
    tum = df[df["label"] != "normal"].groupby("label")["tumor_area_pct"].median()
    return {
        "n_images": int(len(df)),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "imbalance_ratio": round(max(counts.values()) / max(min(counts.values()), 1), 2),
        "median_width": int(df["width"].median()),
        "median_height": int(df["height"].median()),
        "min_size": [int(df["width"].min()), int(df["height"].min())],
        "max_size": [int(df["width"].max()), int(df["height"].max())],
        "multi_mask_images": int((df["n_masks"] > 1).sum()),
        "median_tumor_area_pct": {k: round(float(v), 2) for k, v in tum.items()},
        "missing_values": int(df.drop(columns=["mask_paths"]).isna().sum().sum()),
        "cleaning": cleaning,
        "split_counts": df["split"].value_counts().to_dict() if "split" in df else {},
    }


FIGURES = [
    ("01_distributie_clase.png", class_distribution),
    ("02_exemple_imagini.png", sample_mosaic),
    ("03_dimensiuni_imagini.png", image_sizes),
    ("04_intensitate_pixeli.png", intensity_distribution),
    ("05_imagine_medie.png", mean_images),
    ("06_contur_tumori.png", mask_overlays),
    ("07_suprafata_tumora.png", tumor_area),
    ("09_split_train_val_test.png", split_distribution),
]


def run_eda(df: pd.DataFrame, cleaning: dict, figures_dir, log=print) -> dict:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for fname, fn in FIGURES:
        fn(df, figures_dir / fname)
        log(f"  EDA: {fname}")
    data_quality(df, cleaning, figures_dir / "08_calitatea_datelor.png")
    augmentation_examples(df, figures_dir / "10_augmentare.png")
    log("  EDA: 08_calitatea_datelor.png, 10_augmentare.png")
    return summary(df, cleaning)
