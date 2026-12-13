"""Baza de date: fiecare predicție este salvată (audit + monitorizare + feedback de la medic).

Implicit SQLite (un fișier, zero instalare). Pentru producție se schimbă doar
BUSI_DB_URL, de ex. postgresql+psycopg://user:parola@host/busi (vezi docker-compose).
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from ..config import PROJECT_ROOT


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    filename: Mapped[str] = mapped_column(String(255))
    label: Mapped[str] = mapped_column(String(20), index=True)
    confidence: Mapped[float] = mapped_column(Float)
    p_normal: Mapped[float] = mapped_column(Float)
    p_benign: Mapped[float] = mapped_column(Float)
    p_malignant: Mapped[float] = mapped_column(Float)
    model: Mapped[str] = mapped_column(String(100))
    inference_ms: Mapped[float] = mapped_column(Float)
    feedback_label: Mapped[str | None] = mapped_column(String(20), nullable=True)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "filename": self.filename,
            "label": self.label,
            "confidence": self.confidence,
            "probabilities": {
                "normal": self.p_normal,
                "benign": self.p_benign,
                "malignant": self.p_malignant,
            },
            "model": self.model,
            "inference_ms": self.inference_ms,
            "feedback_label": self.feedback_label,
        }


def default_db_url() -> str:
    return os.getenv("BUSI_DB_URL", f"sqlite:///{PROJECT_ROOT / 'data' / 'predictions.db'}")


class Database:
    def __init__(self, url: str | None = None):
        url = url or default_db_url()
        if url.startswith("sqlite:///"):
            os.makedirs(os.path.dirname(url.removeprefix("sqlite:///")) or ".", exist_ok=True)
        args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, connect_args=args)
        Base.metadata.create_all(self.engine)
        self.session_factory = sessionmaker(self.engine, expire_on_commit=False)

    def session(self) -> Session:
        return self.session_factory()

    def add(self, filename: str, result: dict) -> Prediction:
        p = result["probabilities"]
        row = Prediction(
            filename=filename[:255],
            label=result["label"],
            confidence=result["confidence"],
            p_normal=p["normal"],
            p_benign=p["benign"],
            p_malignant=p["malignant"],
            model=result["model"],
            inference_ms=result["inference_ms"],
        )
        with self.session() as s:
            s.add(row)
            s.commit()
            s.refresh(row)
        return row

    def list(self, limit: int = 50, offset: int = 0, label: str | None = None) -> list[Prediction]:
        q = select(Prediction).order_by(Prediction.id.desc()).limit(limit).offset(offset)
        if label:
            q = q.where(Prediction.label == label)
        with self.session() as s:
            return list(s.scalars(q))

    def get(self, pred_id: int) -> Prediction | None:
        with self.session() as s:
            return s.get(Prediction, pred_id)

    def set_feedback(self, pred_id: int, label: str) -> Prediction | None:
        with self.session() as s:
            row = s.get(Prediction, pred_id)
            if row is None:
                return None
            row.feedback_label = label
            s.commit()
            s.refresh(row)
            return row

    def delete(self, pred_id: int) -> bool:
        with self.session() as s:
            row = s.get(Prediction, pred_id)
            if row is None:
                return False
            s.delete(row)
            s.commit()
            return True

    def stats(self) -> dict:
        with self.session() as s:
            total = s.scalar(select(func.count(Prediction.id))) or 0
            by_label = dict(s.execute(
                select(Prediction.label, func.count()).group_by(Prediction.label)).all())
            avg_conf = s.scalar(select(func.avg(Prediction.confidence)))
            avg_ms = s.scalar(select(func.avg(Prediction.inference_ms)))
            fb = list(s.execute(select(Prediction.label, Prediction.feedback_label)
                                .where(Prediction.feedback_label.is_not(None))).all())
        agree = sum(1 for a, b in fb if a == b)
        return {
            "total_predictions": int(total),
            "by_label": {k: int(v) for k, v in by_label.items()},
            "avg_confidence": round(float(avg_conf), 4) if avg_conf is not None else None,
            "avg_inference_ms": round(float(avg_ms), 1) if avg_ms is not None else None,
            "feedback_count": len(fb),
            "feedback_agreement": round(agree / len(fb), 4) if fb else None,
        }
