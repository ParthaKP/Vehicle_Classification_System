from __future__ import annotations
from datetime import datetime
from typing import List
from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from backend.app.database.base import Base

def utc_now_naive() -> datetime:
    """Return UTC time in SQLite-compatible form."""
    return datetime.utcnow()

class Prediction(Base):
    """One successful inference persisted in history."""
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    predicted_class: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    processing_time_ms: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now_naive, index=True, nullable=False)
    class_probabilities: Mapped[List["PredictionProbability"]] = relationship(
        back_populates="prediction", cascade="all, delete-orphan",
        order_by="PredictionProbability.class_index", lazy="selectin")

class PredictionProbability(Base):
    """A class probability associated with its prediction."""
    __tablename__ = "prediction_probabilities"
    __table_args__ = (UniqueConstraint("prediction_id", "class_name", name="uq_prediction_class"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id", ondelete="CASCADE"), index=True, nullable=False)
    class_index: Mapped[int] = mapped_column(Integer, nullable=False)
    class_name: Mapped[str] = mapped_column(String(80), nullable=False)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    prediction: Mapped[Prediction] = relationship(back_populates="class_probabilities")
