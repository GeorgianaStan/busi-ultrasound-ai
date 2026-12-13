"""API REST (FastAPI) + interfața web.

Pornire:   uvicorn busi.api.main:app --reload      (sau: make serve)
Documentație interactivă (Swagger): http://localhost:8000/docs
"""
from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from .. import __version__
from ..config import CLASSES, Config
from ..predict import Predictor
from .db import Database

log = logging.getLogger("busi.api")
STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/bmp", "image/webp"}


class FeedbackIn(BaseModel):
    true_label: Literal["normal", "benign", "malignant"]


def load_predictor() -> Predictor | None:
    try:
        return Predictor(Config().artifacts_dir)
    except FileNotFoundError as exc:
        log.warning("Model indisponibil: %s", exc)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = load_predictor()
    app.state.db = Database()
    yield


app = FastAPI(
    title="BUSI - Clasificare ecografii mamare",
    description=(
        "API pentru clasificarea ecografiilor mamare în **normal / benign / malign** "
        "cu explicație vizuală Grad-CAM. Proiect educațional - **nu** este dispozitiv medical."
    ),
    version=__version__,
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _predictor(request: Request) -> Predictor:
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(503, "Modelul nu este antrenat încă. Rulați `make train`.")
    return predictor


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health", tags=["sistem"])
def health(request: Request):
    p = request.app.state.predictor
    return {"status": "ok", "model_loaded": p is not None,
            "model": p.model_name if p else None, "version": __version__}


@app.get("/api/model", tags=["model"])
def model_info(request: Request):
    """Metadatele modelului final: arhitectură, metrici pe test, data antrenării."""
    return _predictor(request).metadata


@app.post("/api/predict", tags=["predicții"])
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Ecografie (PNG/JPG)"),
    gradcam: bool = Query(True, description="Include harta Grad-CAM în răspuns"),
):
    predictor = _predictor(request)
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, f"Tip de fișier neacceptat: {file.content_type}")
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(400, "Fișierul este gol.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Fișierul depășește 10 MB.")
    try:
        image = Image.open(io.BytesIO(content))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Fișierul nu este o imagine validă.") from None

    result = predictor.predict(image, with_gradcam=gradcam)
    row = request.app.state.db.add(file.filename or "upload", result)
    return {"id": row.id, "created_at": row.created_at.isoformat(), **result}


@app.get("/api/predictions", tags=["predicții"])
def list_predictions(
    request: Request,
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
    label: Literal["normal", "benign", "malignant"] | None = None,
):
    return [r.to_dict() for r in request.app.state.db.list(limit, offset, label)]


@app.get("/api/predictions/{pred_id}", tags=["predicții"])
def get_prediction(request: Request, pred_id: int):
    row = request.app.state.db.get(pred_id)
    if row is None:
        raise HTTPException(404, "Predicția nu există.")
    return row.to_dict()


@app.patch("/api/predictions/{pred_id}/feedback", tags=["predicții"])
def feedback(request: Request, pred_id: int, body: FeedbackIn):
    """Medicul confirmă sau corectează diagnosticul -> date pentru reantrenare."""
    row = request.app.state.db.set_feedback(pred_id, body.true_label)
    if row is None:
        raise HTTPException(404, "Predicția nu există.")
    return row.to_dict()


@app.delete("/api/predictions/{pred_id}", status_code=204, tags=["predicții"])
def delete_prediction(request: Request, pred_id: int):
    if not request.app.state.db.delete(pred_id):
        raise HTTPException(404, "Predicția nu există.")


@app.get("/api/stats", tags=["monitorizare"])
def stats(request: Request):
    """Monitorizare: distribuția predicțiilor, încrederea medie, acordul cu medicii."""
    return {"classes": CLASSES, **request.app.state.db.stats()}
