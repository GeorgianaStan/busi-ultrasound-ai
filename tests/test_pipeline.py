"""Test end-to-end al pipeline-ului ML pe date sintetice (1-2 epoci, fără pre-antrenare)."""
import json
import shutil

import pytest

from busi.config import Config
from busi.pipeline import main
from busi.predict import Predictor


@pytest.mark.slow
def test_full_pipeline_produces_artifacts(synthetic_root, tmp_path, monkeypatch):
    data = tmp_path / "data"
    shutil.copytree(synthetic_root.parent, data / "raw")
    for key, value in {
        "DATA_DIR": data, "ARTIFACTS_DIR": tmp_path / "artifacts",
        "REPORTS_DIR": tmp_path / "reports", "PRETRAINED": "false",
        "EPOCHS_CNN": 1, "EPOCHS_TL": 1, "IMG_SIZE": 64, "BATCH_SIZE": 8,
    }.items():
        monkeypatch.setenv(f"BUSI_{key}", str(value))

    main(["all", "--models", "CNN simplu", "ResNet18"])
    cfg = Config()

    meta = json.loads((cfg.artifacts_dir / "metadata.json").read_text())
    assert meta["final_model"]["name"]
    assert (cfg.reports_dir / "comparatie_modele.csv").exists()
    assert len(list(cfg.figures_dir.glob("*.png"))) >= 15

    result = Predictor(cfg.artifacts_dir).predict(
        __import__("PIL.Image", fromlist=["Image"]).new("RGB", (100, 100))
    )
    assert result["label"] in meta["classes"]
