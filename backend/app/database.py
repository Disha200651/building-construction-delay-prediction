"""SQLite persistence for tracked projects, scenarios, prediction logs and batch runs."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "sitepulse.db"
DB_PATH = Path(os.environ.get("SITEPULSE_DB", str(DEFAULT_DB_PATH)))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False}, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False, class_=Session)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.isoformat(timespec="seconds") + "Z"
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


class Base(DeclarativeBase):
    pass


class SavedProject(Base):
    __tablename__ = "saved_projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    risk_tier: Mapped[str] = mapped_column(String(16), nullable=False)
    delay_probability: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_delay_days: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_completion_date: Mapped[str | None] = mapped_column(String(32), nullable=True)
    project_json: Mapped[str] = mapped_column(Text, nullable=False)
    prediction_json: Mapped[str] = mapped_column(Text, nullable=False)


class SavedScenario(Base):
    __tablename__ = "saved_scenarios"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    saved_project_id: Mapped[int | None] = mapped_column(ForeignKey("saved_projects.id"), nullable=True)
    baseline_probability: Mapped[float] = mapped_column(Float, nullable=False)
    adjusted_probability: Mapped[float] = mapped_column(Float, nullable=False)
    delay_delta_days: Mapped[float] = mapped_column(Float, nullable=False)
    risk_delta_pct: Mapped[float] = mapped_column(Float, nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    endpoint: Mapped[str] = mapped_column(String(40), nullable=False)
    risk_tier: Mapped[str | None] = mapped_column(String(16), nullable=True)
    delay_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    predicted_delay_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    detail_json: Mapped[str | None] = mapped_column(Text, nullable=True)


class BatchRun(Base):
    __tablename__ = "batch_runs"

    id: Mapped[str] = mapped_column(String(24), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    rows_total: Mapped[int] = mapped_column(Integer, nullable=False)
    rows_scored: Mapped[int] = mapped_column(Integer, nullable=False)
    summary_json: Mapped[str] = mapped_column(Text, nullable=False)
    report_csv: Mapped[str] = mapped_column(Text, nullable=False)
    rows_json: Mapped[str | None] = mapped_column(Text, nullable=True)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    # Lightweight migration for databases created before batch rows were stored.
    batch_cols = {c["name"] for c in inspect(engine).get_columns("batch_runs")}
    if "rows_json" not in batch_cols:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE batch_runs ADD COLUMN rows_json TEXT"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
