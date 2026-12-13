"""Antrenarea și monitorizarea modelelor.

- Loss: CrossEntropy cu ponderi pe clase (setul e dezechilibrat)
- Optimizator: AdamW + learning rate care scade lin (Cosine Annealing)
- La fiecare epocă măsurăm loss/accuracy pe train și validare + F1 pe validare
- Păstrăm automat varianta cu cel mai bun F1 pe validare (checkpointing / early stopping)
  -> evităm overfitting-ul fără să ne uităm la setul de test.
"""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .config import Config
from .models import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")  # Mac cu Apple Silicon
    return torch.device("cpu")


@torch.no_grad()
def predict_loader(model, loader, device, criterion=None):
    """Rulează modelul pe un set: întoarce loss mediu, etichete reale, probabilități."""
    model.eval()
    total_loss, n = 0.0, 0
    y_true, probs = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if criterion is not None:
            total_loss += criterion(logits, y).item() * len(y)
        n += len(y)
        probs.append(torch.softmax(logits, 1).cpu())
        y_true.append(y.cpu())
    probs = torch.cat(probs).numpy()
    return total_loss / max(n, 1), torch.cat(y_true).numpy(), probs


def train_model(name: str, loaders: dict, weights: torch.Tensor, cfg: Config, log=print):
    seed_everything(cfg.seed)
    device = get_device()
    is_cnn = name == "CNN simplu"
    epochs = cfg.epochs_cnn if is_cnn else cfg.epochs_tl
    lr = cfg.lr_cnn if is_cnn else cfg.lr_tl

    model = build_model(name, pretrained=cfg.pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc", "val_f1")}
    best = {"f1": -1.0, "epoch": 0, "state": None}
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, correct, n = 0.0, 0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        scheduler.step()

        val_loss, y_val, p_val = predict_loader(model, loaders["val"], device, criterion)
        val_pred = p_val.argmax(1)
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        history["train_loss"].append(run_loss / n)
        history["train_acc"].append(correct / n)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(float((val_pred == y_val).mean()))
        history["val_f1"].append(float(val_f1))

        if val_f1 > best["f1"]:
            best = {"f1": float(val_f1), "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        log(
            f"[{name}] epoca {epoch:>2}/{epochs}  "
            f"loss {history['train_loss'][-1]:.3f}/{val_loss:.3f}  "
            f"acc {history['train_acc'][-1]:.3f}/{history['val_acc'][-1]:.3f}  F1 val {val_f1:.3f}"
        )

    model.load_state_dict(best["state"])
    info = {
        "best_epoch": best["epoch"],
        "best_val_f1": best["f1"],
        "train_time_s": round(time.time() - start, 1),
        "epochs": epochs,
        "lr": lr,
        "device": str(device),
    }
    return model, history, info
