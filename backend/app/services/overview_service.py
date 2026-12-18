"""Overview dashboard data: live predictions for the held-out portfolio, timeline and S-curves."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from ml import features as F
from app.services.model_service import ModelService, _is_number


def _add_days(iso_date: str | None, days: float | None) -> str | None:
    if iso_date is None or days is None:
        return None
    try:
        base = date.fromisoformat(iso_date[:10])
    except ValueError:
        return None
    return (base + timedelta(days=int(round(days)))).isoformat()


def _build_scurve(entry: dict[str, Any], p10: float, p50: float, p90: float) -> dict[str, Any]:
    duration = float(entry.get("planned_duration_days") or 0.0)
    history = [h for h in entry.get("history", []) if h.get("elapsed_days") is not None]
    history.sort(key=lambda h: float(h["elapsed_days"]))

    def pt(day: Any, prog: Any) -> list[float] | None:
        if day is None or prog is None:
            return None
        return [round(float(day), 1), round(float(prog), 1)]

    planned_pts = [[0.0, 0.0]]
    actual_pts = [[0.0, 0.0]]
    for h in history:
        p = pt(h.get("elapsed_days"), h.get("planned_progress_pct"))
        a = pt(h.get("elapsed_days"), h.get("task_progress_pct"))
        if p is not None:
            planned_pts.append(p)
        if a is not None:
            actual_pts.append(a)
    if duration > 0:
        planned_pts.append([round(duration, 1), 100.0])

    actual_finish_day = duration + float(entry.get("true_delay_days") or 0.0)
    if actual_pts[-1][1] < 100.0 and actual_finish_day > actual_pts[-1][0]:
        actual_pts.append([round(actual_finish_day, 1), 100.0])

    last_day, last_progress = actual_pts[-1]
    p50_finish_day = max(last_day + 0.5, duration + max(p50, 0.0))
    p90_finish_day = max(p50_finish_day, duration + max(p90, 0.0))
    p10_finish_day = max(last_day + 0.25, duration + max(p10, 0.0))
    return {
        "planned": planned_pts,
        "actual": actual_pts,
        "forecast_p50": [[last_day, last_progress], [round(p50_finish_day, 1), 100.0]],
        "forecast_p90": [[last_day, last_progress], [round(p90_finish_day, 1), 100.0]],
        "markers": {
            "planned_finish_day": round(duration, 1),
            "p10_finish_day": round(p10_finish_day, 1),
            "p50_finish_day": round(p50_finish_day, 1),
            "p90_finish_day": round(p90_finish_day, 1),
            "actual_finish_day": round(actual_finish_day, 1),
        },
    }


def build_overview(registry: ModelService, tracked_sites: int = 0) -> dict[str, Any]:
    """Score the held-out portfolio with the live models and assemble dashboard payloads."""
    projects = registry.portfolio.get("projects", [])
    if not projects:
        return {
            "kpis": {
                "active_sites": 0,
                "high_risk_sites": 0,
                "medium_risk_sites": 0,
                "low_risk_sites": 0,
                "avg_predicted_delay_days": 0.0,
                "avg_delay_probability_pct": 0.0,
                "tracked_sites": tracked_sites,
            },
            "best_model": registry.metrics.get("best_summary", {}),
            "tier_counts": {"Low": 0, "Medium": 0, "High": 0},
            "timeline": [],
            "drivers": registry.metrics.get("feature_importance", {}).get("days", [])[:8],
            "model_version": registry.model_version,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    inputs = pd.DataFrame([p.get("inputs", {}) for p in projects], columns=F.RAW_FEATURES)
    scored = registry.score_frame(inputs)

    timeline: list[dict[str, Any]] = []
    tier_counts = {"Low": 0, "Medium": 0, "High": 0}
    today_iso = date.today().isoformat()
    for i, entry in enumerate(projects):
        proba = float(scored["proba"][i])
        point = float(scored["pred"][i])
        p10 = float(scored["p10"][i])
        p50 = float(scored["p50"][i])
        p90 = float(scored["p90"][i])
        tier = registry.risk_tier(proba)
        tier_counts[tier] += 1
        planned_finish = entry.get("planned_finish_date")
        actual_finish = entry.get("actual_finish_date")
        start_date = entry.get("start_date")
        is_completed = bool(actual_finish and str(actual_finish)[:10] <= today_iso)
        variance_days = None
        if actual_finish and planned_finish:
            try:
                variance_days = (
                    date.fromisoformat(str(actual_finish)[:10]) - date.fromisoformat(str(planned_finish)[:10])
                ).days
            except ValueError:
                variance_days = None
        timeline.append(
            {
                "project_id": entry["project_id"],
                "project_name": entry.get("project_name") or entry["project_id"],
                "phase": entry.get("phase"),
                "project_type": entry.get("project_type"),
                "region": entry.get("region"),
                "start_date": start_date,
                "report_date": entry.get("report_date"),
                "planned_duration_days": entry.get("planned_duration_days"),
                "elapsed_days": entry.get("elapsed_days"),
                "planned_finish_date": planned_finish,
                "actual_finish_date": actual_finish,
                "p10_finish_date": _add_days(start_date, (entry.get("planned_duration_days") or 0) + p10),
                "p50_finish_date": _add_days(start_date, (entry.get("planned_duration_days") or 0) + p50),
                "p90_finish_date": _add_days(start_date, (entry.get("planned_duration_days") or 0) + p90),
                "delay_probability": round(proba, 4),
                "delay_probability_pct": round(proba * 100.0, 1),
                "risk_tier": tier,
                "p10_days": round(p10, 1),
                "p50_days": round(p50, 1),
                "p90_days": round(p90, 1),
                "predicted_delay_days": round(p50, 1),
                "point_model_days": round(point, 1),
                "status": "Completed" if is_completed else "Active",
                "variance_days": variance_days,
                "true_delay_days": entry.get("true_delay_days"),
                "true_is_delayed": entry.get("true_is_delayed"),
                "scurve": _build_scurve(entry, p10, p50, p90),
            }
        )

    p50_delays = [t["p50_days"] for t in timeline]
    kpis = {
        "active_sites": len(timeline),
        "high_risk_sites": tier_counts["High"],
        "medium_risk_sites": tier_counts["Medium"],
        "low_risk_sites": tier_counts["Low"],
        "avg_predicted_delay_days": round(float(np.mean(p50_delays)), 1) if p50_delays else 0.0,
        "avg_delay_probability_pct": round(float(np.mean([t["delay_probability_pct"] for t in timeline])), 1) if p50_delays else 0.0,
        "tracked_sites": int(tracked_sites),
    }
    reg = registry.metrics.get("regression", {})
    best_model = {
        "classification": registry.metrics["best_summary"]["classification"],
        "regression": registry.metrics["best_summary"]["regression"],
        "quantile_coverage_pct": round(float(reg.get("quantile", {}).get("coverage_p10_p90", 0.0)) * 100.0, 1),
    }
    return {
        "kpis": kpis,
        "best_model": best_model,
        "tier_counts": tier_counts,
        "timeline": timeline,
        "drivers": registry.metrics.get("feature_importance", {}).get("days", [])[:8],
        "model_version": registry.model_version,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
