"""Fixture-uri comune.

Testele NU au nevoie de setul real și nici de un model antrenat:
- `synthetic_root` generează imagini artificiale cu structura BUSI
- `artifacts_dir` salvează un CNN mic, neantrenat, + metadata.json
Astfel testele rulează în câteva secunde, și local, și în GitHub Actions.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_synthetic_dataset import make  # noqa: E402

from busi.config import CLASSES  # noqa: E402
from busi.models import build_model  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    return make(tmp_path_factory.mktemp("data") / "raw", per_class=8, seed=0)


@pytest.fixture(scope="session")
def artifacts_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("artifacts")
    (d / "models").mkdir()
    torch.manual_seed(0)
    torch.save(build_model("CNN simplu").state_dict(), d / "models" / "cnn_simplu.pth")
    meta = {
        "created_at": "2026-01-01T00:00:00+00:00",
        "classes": CLASSES,
        "img_size": 64,
        "final_model": {"name": "CNN simplu", "members": ["CNN simplu"]},
        "models": {"CNN simplu": {"file": "models/cnn_simplu.pth", "params": 1}},
        "test_metrics": {"accuracy": 0.9, "f1_macro": 0.88, "recall_malignant": 0.85,
                         "precision_malignant": 0.8, "auc_macro": 0.95},
        "n_test": 117,
    }
    (d / "metadata.json").write_text(json.dumps(meta))
    return d


def png_bytes(size=(120, 100), color=90) -> bytes:
    buf = io.BytesIO()
    Image.new("L", size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def client(artifacts_dir, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("BUSI_ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setenv("BUSI_DB_URL", f"sqlite:///{tmp_path / 'test.db'}")
    from busi.api.main import app

    with TestClient(app) as c:
        yield c
