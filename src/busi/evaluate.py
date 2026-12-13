"""Metrici de evaluare și grafice de rezultate.

Accuracy  = din toate imaginile, câte au fost clasificate corect.
Precision = din cazurile pe care modelul le-a numit 'malign', câte chiar erau maligne.
            (precizie mică => alarme false, paciente speriate inutil)
Recall    = din cazurile cu adevărat maligne, câte a găsit modelul (sensibilitate).
            (recall mic => cancere ratate - cea mai gravă eroare în medicină)
F1-score  = media armonică dintre precision și recall; bună când clasele sunt dezechilibrate.
Macro     = media pe cele 3 clase, fiecare clasă cântărește la fel.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize  # noqa: E402

from .config import CLASSES, CLASSES_RO  # noqa: E402

LABELS_RO = [CLASSES_RO[c] for c in CLASSES]
PALETTE = {"normal": "#2a9d8f", "benign": "#e9c46a", "malignant": "#e76f51"}
MALIGNANT = CLASSES.index("malignant")


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_pred = probs.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(CLASSES)), average=None, zero_division=0
    )
    try:
        auc = roc_auc_score(
            label_binarize(y_true, classes=range(len(CLASSES))), probs, average="macro"
        )
    except ValueError:  # o clasă lipsește din set (doar în teste cu date mici)
        auc = float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p.mean()),
        "recall_macro": float(r.mean()),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_malignant": float(r[MALIGNANT]),
        "precision_malignant": float(p[MALIGNANT]),
        "auc_macro": float(auc),
        "per_class": {
            CLASSES[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])}
            for i in range(len(CLASSES))
        },
    }


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_history(histories: dict, infos: dict, path) -> None:
    """Loss și accuracy pe parcursul antrenării (train vs validare) pentru fiecare model."""
    n = len(histories)
    fig, axes = plt.subplots(n, 3, figsize=(15, 3.6 * n), squeeze=False)
    for row, (name, h) in enumerate(histories.items()):
        ep = range(1, len(h["train_loss"]) + 1)
        best = infos[name]["best_epoch"]
        for ax, (keys, title) in zip(
            axes[row],
            [
                (("train_loss", "val_loss"), "Loss"),
                (("train_acc", "val_acc"), "Accuracy"),
                (("val_f1",), "F1 macro (validare)"),
            ], strict=False,
        ):
            for k in keys:
                ax.plot(ep, h[k], marker="o", ms=3, label="train" if "train" in k else "validare")
            ax.axvline(best, color="grey", ls="--", lw=1, label=f"cea mai bună epocă ({best})")
            ax.set_title(f"{name} - {title}")
            ax.set_xlabel("Epoca")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend(fontsize=8)
    _save(fig, path)


def plot_confusion_matrices(results: dict, y_true: np.ndarray, path) -> None:
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2), squeeze=False)
    for ax, (name, probs) in zip(axes[0], results.items(), strict=False):
        cm = confusion_matrix(y_true, probs.argmax(1), labels=range(len(CLASSES)))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=LABELS_RO, yticklabels=LABELS_RO)
        ax.set_title(name)
        ax.set_xlabel("Predicție")
        ax.set_ylabel("Real")
    _save(fig, path)


def plot_single_confusion(y_true, probs, title, path) -> None:
    cm = confusion_matrix(y_true, probs.argmax(1), labels=range(len(CLASSES)))
    cm_pct = cm / cm.sum(1, keepdims=True).clip(min=1) * 100
    annot = np.array(
        [[f"{v}\n({p:.0f}%)" for v, p in zip(r, rp, strict=True)]
         for r, rp in zip(cm, cm_pct, strict=True)]
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    sns.heatmap(cm_pct, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=LABELS_RO, yticklabels=LABELS_RO, vmin=0, vmax=100)
    ax.set_title(title)
    ax.set_xlabel("Predicția modelului")
    ax.set_ylabel("Diagnostic real")
    _save(fig, path)


def plot_roc(y_true, probs, title, path) -> None:
    y_bin = label_binarize(y_true, classes=range(len(CLASSES)))
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    for i, cls in enumerate(CLASSES):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        auc = roc_auc_score(y_bin[:, i], probs[:, i])
        ax.plot(fpr, tpr, color=PALETTE[cls], lw=2, label=f"{CLASSES_RO[cls]} (AUC={auc:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="aleator (AUC=0.50)")
    ax.set_xlabel("Rata alarmelor false")
    ax.set_ylabel("Rata de detecție (recall)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    _save(fig, path)


def plot_comparison(table: pd.DataFrame, path) -> None:
    cols = ["accuracy", "f1_macro", "recall_malignant", "auc_macro"]
    names = {"accuracy": "Accuracy", "f1_macro": "F1 macro",
             "recall_malignant": "Recall malign", "auc_macro": "AUC"}
    long = table[["model", *cols]].melt("model", var_name="metrica", value_name="valoare")
    long["metrica"] = long["metrica"].map(names)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.barplot(data=long, x="metrica", y="valoare", hue="model", ax=ax, palette="viridis")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_title("Comparația modelelor pe setul de test")
    ax.set_xlabel("")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, path)
