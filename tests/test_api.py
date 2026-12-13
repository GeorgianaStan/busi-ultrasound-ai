"""Teste de API: contract, validări, erori și persistența în baza de date."""
import pytest

from .conftest import png_bytes


def upload(client, content=None, name="eco.png", ctype="image/png", **params):
    content = png_bytes() if content is None else content
    return client.post("/api/predict", files={"file": (name, content, ctype)}, params=params)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_index_page_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "BUSI" in r.text


def test_model_info(client):
    body = client.get("/api/model").json()
    assert body["final_model"]["name"] == "CNN simplu"
    assert "f1_macro" in body["test_metrics"]


def test_predict_contract(client):
    r = upload(client)
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in {"normal", "benign", "malignant"}
    assert set(body["probabilities"]) == {"normal", "benign", "malignant"}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert body["confidence"] == pytest.approx(max(body["probabilities"].values()))
    assert body["gradcam_png_base64"].startswith("iVBOR")  # semnătura PNG în base64
    assert body["id"] >= 1


def test_predict_without_gradcam(client):
    body = upload(client, gradcam=False).json()
    assert "gradcam_png_base64" not in body


def test_predict_is_deterministic(client):
    a, b = upload(client).json(), upload(client).json()
    assert a["probabilities"] == b["probabilities"]


@pytest.mark.parametrize(
    "content,ctype,status",
    [
        (b"nu sunt o imagine", "image/png", 400),
        (b"", "image/png", 400),
        (b"%PDF-1.4", "application/pdf", 415),
        (b"0" * (10 * 1024 * 1024 + 1), "image/png", 413),
    ],
    ids=["imagine-corupta", "fisier-gol", "tip-gresit", "prea-mare"],
)
def test_predict_rejects_invalid_input(client, content, ctype, status):
    r = upload(client, content=content, ctype=ctype)
    assert r.status_code == status
    assert "detail" in r.json()


def test_history_feedback_stats_and_delete(client):
    pid = upload(client, name="pacient1.png").json()["id"]

    history = client.get("/api/predictions").json()
    assert history[0]["id"] == pid
    assert history[0]["filename"] == "pacient1.png"

    r = client.patch(f"/api/predictions/{pid}/feedback", json={"true_label": "benign"})
    assert r.status_code == 200
    assert r.json()["feedback_label"] == "benign"

    stats = client.get("/api/stats").json()
    assert stats["total_predictions"] >= 1
    assert stats["feedback_count"] == 1

    assert client.delete(f"/api/predictions/{pid}").status_code == 204
    assert client.get(f"/api/predictions/{pid}").status_code == 404


def test_feedback_validation(client):
    pid = upload(client).json()["id"]
    assert client.patch(f"/api/predictions/{pid}/feedback",
                        json={"true_label": "cancer"}).status_code == 422
    assert client.patch("/api/predictions/999999/feedback",
                        json={"true_label": "normal"}).status_code == 404


def test_history_pagination_and_filter(client):
    for _ in range(3):
        upload(client)
    assert len(client.get("/api/predictions", params={"limit": 2}).json()) == 2
    assert client.get("/api/predictions", params={"limit": 0}).status_code == 422
    label = client.get("/api/predictions").json()[0]["label"]
    filtered = client.get("/api/predictions", params={"label": label}).json()
    assert all(r["label"] == label for r in filtered)


def test_service_unavailable_without_model(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("BUSI_ARTIFACTS_DIR", str(tmp_path / "gol"))
    monkeypatch.setenv("BUSI_DB_URL", f"sqlite:///{tmp_path / 'db.sqlite'}")
    from busi.api.main import app

    with TestClient(app) as c:
        assert c.get("/api/health").json()["model_loaded"] is False
        assert upload(c).status_code == 503
