"""SitePulse AI FastAPI application entrypoint.

Run from /backend:
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8010
"""
from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import database as db
from app.database import (
    BatchRun,
    PredictionLog,
    SavedProject,
    SavedScenario,
    get_db,
    init_db,
    iso_utc,
)
from app.schemas import (
    PredictionResponse,
    ProjectInput,
    SaveProjectRequest,
    SavedProjectList,
    SavedProjectResponse,
    ScenarioResponse,
    SimulationRequest,
    SimulationResponse,
)
from app.services.batch_service import (
    MAX_UPLOAD_BYTES,
    BatchValidationError,
    build_template_csv,
    score_batch_csv,
)
from app.services.model_service import ModelService
from app.services.overview_service import build_overview

DEFAULT_CORS = "http://localhost:5183,http://127.0.0.1:5183,http://localhost:4173,http://127.0.0.1:4173"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.registry = ModelService()
    yield


app = FastAPI(
    title="SitePulse AI",
    description="Construction delay prediction API: classification, regression, quantile uncertainty, SHAP drivers and what-if simulation.",
    version="1.0.0",
    lifespan=lifespan,
)

origins = [o.strip() for o in os.environ.get("SITEPULSE_CORS_ORIGINS", DEFAULT_CORS).split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ helpers
def get_registry(request: Request) -> ModelService:
    return request.app.state.registry


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors: list[dict[str, str]] = []
    for err in exc.errors():
        loc = [str(p) for p in err.get("loc", []) if p not in ("body", "query", "path")]
        field = ".".join(loc) or "request"
        errors.append({"field": field, "message": str(err.get("msg", "Invalid value")), "type": str(err.get("type", ""))})
    return JSONResponse(
        status_code=422,
        content={"detail": "Some inputs are invalid. Check the highlighted fields.", "errors": errors},
    )


@app.exception_handler(500)
async def internal_error_handler(request: Request, exc: Exception) -> JSONResponse:  # pragma: no cover
    return JSONResponse(status_code=500, content={"detail": "Unexpected server error."})


def _log_prediction(
    session: Session,
    endpoint: str,
    latency_ms: float,
    result: dict[str, Any] | None = None,
    detail: dict[str, Any] | None = None,
) -> None:
    try:
        session.add(
            PredictionLog(
                endpoint=endpoint,
                risk_tier=result.get("risk_tier") if result else None,
                delay_probability=result.get("delay_probability") if result else None,
                predicted_delay_days=result.get("predicted_delay_days") if result else None,
                latency_ms=round(latency_ms, 2),
                detail_json=json.dumps(detail) if detail else None,
            )
        )
        session.commit()
    except Exception:  # logging must never break a prediction
        session.rollback()


def _serialize_saved_project(row: SavedProject) -> dict[str, Any]:
    return {
        "id": row.id,
        "name": row.name,
        "created_at": iso_utc(row.created_at),
        "risk_tier": row.risk_tier,
        "delay_probability": row.delay_probability,
        "delay_probability_pct": round(row.delay_probability * 100.0, 1),
        "predicted_delay_days": row.predicted_delay_days,
        "predicted_completion_date": row.predicted_completion_date,
        "project": json.loads(row.project_json),
        "prediction": json.loads(row.prediction_json),
    }


def _serialize_scenario(row: SavedScenario) -> dict[str, Any]:
    return {
        "id": row.id,
        "name": row.name,
        "created_at": iso_utc(row.created_at),
        "saved_project_id": row.saved_project_id,
        "baseline_probability": row.baseline_probability,
        "adjusted_probability": row.adjusted_probability,
        "delay_delta_days": row.delay_delta_days,
        "risk_delta_pct": row.risk_delta_pct,
    }


# ------------------------------------------------------------------- routes
@app.get("/")
def root() -> dict[str, Any]:
    return {
        "name": "SitePulse AI API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
        "endpoints": [
            "GET /api/health",
            "GET /api/metrics",
            "GET /api/overview",
            "POST /api/predict",
            "POST /api/simulate",
            "POST /api/batch-score",
            "GET /api/batch-score/{run_id}/export",
            "POST /api/batch-score/{run_id}/save",
            "GET /api/batch-template",
            "GET /api/projects",
            "POST /api/projects",
            "GET /api/scenarios",
        ],
    }


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    registry: ModelService = request.app.state.registry
    now = datetime.now(timezone.utc)
    return {
        "status": "ok",
        "model_version": registry.model_version,
        "trained_at": registry.trained_at,
        "best_models": registry.best_models,
        "artifacts_loaded": True,
        "tasks": ["classification", "regression", "quantile_regression", "shap"],
        "database": {"engine": "sqlite", "file": db.DB_PATH.name},
        "dataset_source": registry.metadata.get("dataset", {}).get("source"),
        "uptime_seconds": round((now - registry.loaded_at).total_seconds(), 1),
        "server_time": now.isoformat(timespec="seconds"),
    }


@app.get("/api/metrics")
def get_metrics(request: Request) -> dict[str, Any]:
    return get_registry(request).metrics


@app.get("/api/overview")
def get_overview(request: Request, session: Session = Depends(get_db)) -> dict[str, Any]:
    registry = get_registry(request)
    tracked = session.scalar(select(func.count()).select_from(SavedProject)) or 0
    return build_overview(registry, tracked_sites=int(tracked))


@app.post("/api/predict", response_model=PredictionResponse)
def predict(payload: ProjectInput, request: Request, session: Session = Depends(get_db)) -> dict[str, Any]:
    registry = get_registry(request)
    raw = payload.model_dump(mode="json")
    started = time.perf_counter()
    result = registry.predict(raw)
    latency = (time.perf_counter() - started) * 1000.0
    _log_prediction(session, "predict", latency, result)
    return result


@app.post("/api/simulate", response_model=SimulationResponse)
def simulate(payload: SimulationRequest, request: Request, session: Session = Depends(get_db)) -> dict[str, Any]:
    registry = get_registry(request)
    project_raw = payload.project.model_dump(mode="json")
    adjustments = payload.adjustments.model_dump()
    started = time.perf_counter()
    result = registry.simulate(project_raw, adjustments)
    latency = (time.perf_counter() - started) * 1000.0

    if payload.save_scenario:
        base_name = payload.scenario_name or f"What-if: {project_raw.get('project_name') or 'Scenario'}"
        scenario = SavedScenario(
            name=base_name.strip()[:160] or "What-if scenario",
            saved_project_id=payload.saved_project_id,
            baseline_probability=result["baseline"]["delay_probability"],
            adjusted_probability=result["adjusted"]["delay_probability"],
            delay_delta_days=result["delta"]["delay_delta_days"],
            risk_delta_pct=result["delta"]["risk_delta_pct"],
            payload_json=json.dumps({"project": project_raw, "adjustments": adjustments, "result": result}),
        )
        session.add(scenario)
        session.commit()
        session.refresh(scenario)
        result["scenario_id"] = scenario.id

    _log_prediction(
        session,
        "simulate",
        latency,
        result["baseline"],
        detail={"delta": result["delta"], "adjustments": adjustments},
    )
    return result


@app.post("/api/batch-score")
async def batch_score(
    request: Request,
    file: UploadFile = File(...),
    session: Session = Depends(get_db),
) -> Any:
    registry = get_registry(request)
    filename = (file.filename or "upload.csv").replace("\\", "/").split("/")[-1]
    if not filename.lower().endswith((".csv", ".txt")):
        return JSONResponse(
            status_code=415,
            content={"detail": "Unsupported file type. Upload a .csv file.", "errors": []},
        )
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        return JSONResponse(
            status_code=413,
            content={"detail": "CSV is larger than 5 MB. Split the file and upload it in parts.", "errors": []},
        )
    try:
        result = score_batch_csv(registry, content, filename)
    except BatchValidationError as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message, "errors": exc.errors})

    report_csv = result.pop("report_csv")
    rows_json = json.dumps(result["rows"])
    run = BatchRun(
        id=result["run_id"],
        filename=filename,
        rows_total=result["summary"]["rows_total"],
        rows_scored=result["summary"]["rows_scored"],
        summary_json=json.dumps(result["summary"]),
        report_csv=report_csv,
        rows_json=rows_json,
    )
    session.add(run)
    session.commit()
    # Raw inputs stay server-side; only the save endpoint reads them.
    for row in result["rows"]:
        row.pop("project_input", None)
    result["export_url"] = f"/api/batch-score/{result['run_id']}/export"
    result["save_url"] = f"/api/batch-score/{result['run_id']}/save"
    return result


@app.get("/api/batch-score/{run_id}/export")
def export_batch(run_id: str, session: Session = Depends(get_db)) -> Response:
    run = session.get(BatchRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Batch run not found.")
    return Response(
        content="\ufeff" + run.report_csv,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="sitepulse_scored_{run_id}.csv"'},
    )


@app.post("/api/batch-score/{run_id}/save")
def save_batch_to_portfolio(run_id: str, session: Session = Depends(get_db)) -> dict[str, Any]:
    """Save every scored row of a batch run to the tracked portfolio."""
    run = session.get(BatchRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Batch run not found.")
    rows = json.loads(run.rows_json) if run.rows_json else []
    if not rows:
        raise HTTPException(status_code=409, detail="This batch run has no stored rows to save. Score the CSV again.")
    saved = 0
    for row in rows:
        project = row.get("project_input") or {}
        name = (row.get("project_name") or project.get("project_name") or "Untitled site").strip()[:160] or "Untitled site"
        p50 = row.get("p50_days", row.get("predicted_delay_days", 0.0))
        forecast = row.get("forecast_completion_date") or row.get("predicted_completion_date")
        prediction = {
            "delay_probability": row["delay_probability"],
            "delay_probability_pct": row["delay_probability_pct"],
            "risk_tier": row["risk_tier"],
            "p10_days": row["p10_days"],
            "p50_days": row["p50_days"],
            "p90_days": row["p90_days"],
            "point_model_days": row.get("point_model_days", p50),
            "predicted_delay_days": p50,
            "planned_completion_date": row.get("planned_completion_date"),
            "forecast_completion_date": forecast,
            "predicted_completion_date": forecast,
            "p10_completion_date": row.get("p10_completion_date"),
            "p50_completion_date": row.get("p50_completion_date"),
            "p90_completion_date": row.get("p90_completion_date"),
            "drivers": row.get("top_drivers", []),
            "model_version": row.get("model_version", ""),
        }
        session.add(
            SavedProject(
                name=name,
                risk_tier=row["risk_tier"],
                delay_probability=row["delay_probability"],
                predicted_delay_days=p50,
                predicted_completion_date=forecast,
                project_json=json.dumps(project),
                prediction_json=json.dumps(prediction),
            )
        )
        saved += 1
    session.commit()
    total = int(session.scalar(select(func.count()).select_from(SavedProject)) or 0)
    return {"saved": saved, "tracked_total": total}


@app.get("/api/batch-template")
def batch_template() -> Response:
    return Response(
        content="\ufeff" + build_template_csv(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="sitepulse_batch_template.csv"'},
    )


@app.get("/api/projects", response_model=SavedProjectList)
def list_projects(
    request: Request,
    session: Session = Depends(get_db),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    total = int(session.scalar(select(func.count()).select_from(SavedProject)) or 0)
    rows = (
        session.execute(select(SavedProject).order_by(SavedProject.id.desc()).limit(limit).offset(offset))
        .scalars()
        .all()
    )
    return {"total": total, "projects": [_serialize_saved_project(r) for r in rows]}


@app.post("/api/projects", response_model=SavedProjectResponse, status_code=201)
def save_project(payload: SaveProjectRequest, request: Request, session: Session = Depends(get_db)) -> dict[str, Any]:
    registry = get_registry(request)
    raw = payload.project.model_dump(mode="json")
    started = time.perf_counter()
    prediction = registry.predict(raw)
    latency = (time.perf_counter() - started) * 1000.0

    name = (payload.name or raw.get("project_name") or "Untitled site").strip() or "Untitled site"
    row = SavedProject(
        name=name[:160],
        risk_tier=prediction["risk_tier"],
        delay_probability=prediction["delay_probability"],
        predicted_delay_days=prediction["p50_days"],
        predicted_completion_date=prediction["forecast_completion_date"],
        project_json=json.dumps(raw),
        prediction_json=json.dumps(prediction),
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    _log_prediction(session, "projects", latency, prediction)
    return _serialize_saved_project(row)


@app.get("/api/scenarios", response_model=list[ScenarioResponse])
def list_scenarios(
    session: Session = Depends(get_db),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[dict[str, Any]]:
    rows = (
        session.execute(select(SavedScenario).order_by(SavedScenario.id.desc()).limit(limit))
        .scalars()
        .all()
    )
    return [_serialize_scenario(r) for r in rows]
