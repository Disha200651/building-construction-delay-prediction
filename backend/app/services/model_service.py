"""Model registry: loading artifacts, scoring, SHAP explanations and what-if simulation."""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from ml import features as F

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "ml" / "artifacts"


class ModelNotReadyError(RuntimeError):
    """Raised when artifacts are missing or cannot be loaded."""


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not (isinstance(v, float) and math.isnan(v))


def parse_start_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "nat"}:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


class ModelService:
    """Holds the trained pipelines and exposes scoring / explanation helpers."""

    def __init__(self, artifacts_dir: Path | str = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        meta_path = self.artifacts_dir / "feature_metadata.json"
        metrics_path = self.artifacts_dir / "metrics.json"
        if not meta_path.exists() or not metrics_path.exists():
            raise ModelNotReadyError(
                "Model artifacts are missing. Run `python -m ml.train` in the backend folder first."
            )

        self.metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.metrics: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8"))
        portfolio_path = self.artifacts_dir / "portfolio.json"
        self.portfolio: dict[str, Any] = (
            json.loads(portfolio_path.read_text(encoding="utf-8")) if portfolio_path.exists() else {"projects": []}
        )

        files = self.metadata["artifacts"]
        try:
            self.clf_pipeline = joblib.load(self.artifacts_dir / files["classifier"])
            self.reg_pipeline = joblib.load(self.artifacts_dir / files["regressor"])
            self.quantile_pipelines = {
                q: joblib.load(self.artifacts_dir / files[f"quantile_{q}"]) for q in ("p10", "p50", "p90")
            }
        except FileNotFoundError as exc:
            raise ModelNotReadyError(
                f"Artifact file not found: {exc.filename}. Run `python -m ml.train` first."
            ) from exc

        self.model_version: str = self.metadata["model_version"]
        self.trained_at: str = self.metadata["trained_at"]
        self.feature_labels: dict[str, str] = self.metadata["feature_labels"]
        self.risk_tiers: dict[str, float] = self.metadata["risk_tiers"]
        self.source_features: list[str] = self.metadata["source_features"]
        self.source_map: list[str] = self.metadata["transformed_source_map"]
        self.best_models: dict[str, Any] = self.metadata["best_models"]
        self._feature_index: dict[str, list[int]] = {
            feat: [i for i, src in enumerate(self.source_map) if src == feat] for feat in self.source_features
        }
        self._explainers: dict[str, Any] = {}
        self.loaded_at = datetime.now(timezone.utc)

    # ------------------------------------------------------------------ helpers
    def risk_tier(self, probability: float) -> str:
        if probability >= float(self.risk_tiers["high_min"]):
            return "High"
        if probability < float(self.risk_tiers["low_max"]):
            return "Low"
        return "Medium"

    def _aggregate(self, phi: np.ndarray) -> np.ndarray:
        out = np.zeros((phi.shape[0], len(self.source_features)), dtype=float)
        for j, feat in enumerate(self.source_features):
            cols = self._feature_index[feat]
            if cols:
                out[:, j] = phi[:, cols].sum(axis=1)
        return out

    def _phi(self, key: str, pipeline, X_full: pd.DataFrame) -> tuple[np.ndarray, float]:
        """SHAP values in the model's additive output space (log-odds / days)."""
        pre = pipeline.named_steps["pre"]
        model = pipeline.named_steps["model"]
        Xt = np.asarray(pre.transform(X_full), dtype=float)
        if hasattr(model, "coef_"):
            coef = np.asarray(model.coef_).ravel()
            base = float(np.asarray(getattr(model, "intercept_", 0.0)).ravel()[0])
            return Xt * coef, base

        explainer = self._explainers.get(key)
        if explainer is None:
            explainer = shap.TreeExplainer(model)
            self._explainers[key] = explainer
        sv = explainer.shap_values(Xt)
        base = explainer.expected_value
        if isinstance(sv, list):
            phi = np.asarray(sv[-1], dtype=float)
            if np.ndim(base) > 0:
                base = np.asarray(base).ravel()[-1]
        else:
            arr = np.asarray(sv, dtype=float)
            if arr.ndim == 3:
                phi = arr[:, :, -1]
                if np.ndim(base) > 0:
                    base = np.asarray(base).ravel()[-1]
            else:
                phi = arr
                if np.ndim(base) > 0:
                    base = np.asarray(base).ravel()[-1]
        return phi, float(np.asarray(base).ravel()[0])

    # ------------------------------------------------------------------ scoring
    def score_frame(self, raw: pd.DataFrame) -> dict[str, Any]:
        """Score raw feature rows. Missing values are handled inside the pipelines."""
        frame = raw.reindex(columns=F.RAW_FEATURES).copy()
        for col in F.RAW_NUMERIC:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
        X_full = F.build_feature_frame(frame)

        proba = self.clf_pipeline.predict_proba(X_full)[:, 1]
        pred = np.clip(self.reg_pipeline.predict(X_full), 0.0, None)
        p10 = np.clip(self.quantile_pipelines["p10"].predict(X_full), 0.0, None)
        p50 = np.clip(self.quantile_pipelines["p50"].predict(X_full), 0.0, None)
        p90 = np.clip(self.quantile_pipelines["p90"].predict(X_full), 0.0, None)
        ordered = np.sort(np.vstack([p10, p50, p90]), axis=0)
        p10, p50, p90 = ordered[0], ordered[1], ordered[2]
        pred = np.clip(pred, p10, p90)
        return {"X_full": X_full, "proba": proba, "pred": pred, "p10": p10, "p50": p50, "p90": p90}

    def drivers_for_frame(self, X_full: pd.DataFrame, k: int = 5) -> list[list[dict[str, Any]]]:
        """Top-k drivers per row using SHAP from both the classifier and the regressor."""
        phi_clf, base = self._phi("clf", self.clf_pipeline, X_full)
        phi_reg, _ = self._phi("reg", self.reg_pipeline, X_full)

        margin = base + phi_clf.sum(axis=1, keepdims=True)
        p = _sigmoid(margin)
        phi_risk_pp = self._aggregate(p - _sigmoid(margin - phi_clf)) * 100.0
        phi_days = self._aggregate(phi_reg)

        rows: list[list[dict[str, Any]]] = []
        for i in range(len(X_full)):
            items: list[dict[str, Any]] = []
            for j, feat in enumerate(self.source_features):
                days = float(phi_days[i, j])
                risk_pp = float(phi_risk_pp[i, j])
                days_r = round(days, 1)
                risk_r = round(risk_pp, 1)
                if days_r == 0.0 and risk_r == 0.0:
                    continue
                label = self.feature_labels.get(feat, feat.replace("_", " ").title())
                direction = "up" if (days + risk_pp) >= 0 else "down"
                if abs(risk_r) >= abs(days_r):
                    text = f"{label} ({'+' if risk_r >= 0 else '-'}{abs(risk_r):.0f}% risk)"
                else:
                    text = f"{label} ({'+' if days_r >= 0 else '-'}{abs(days_r):.1f} days)"
                items.append(
                    {
                        "feature": feat,
                        "label": label,
                        "impact_days": days_r,
                        "impact_risk_pp": risk_r,
                        "direction": direction,
                        "text": text,
                        "_score": abs(days_r) + 0.8 * abs(risk_r),
                    }
                )
            items.sort(key=lambda it: it["_score"], reverse=True)
            top = [{key: v for key, v in it.items() if key != "_score"} for it in items[:k]]
            rows.append(top)
        return rows

    @staticmethod
    def _completion_dates(
        raw: dict[str, Any],
        start_date: date | None,
        p10: float,
        p50: float,
        p90: float,
    ) -> dict[str, str | None]:
        duration = raw.get("planned_duration_days")
        elapsed = raw.get("elapsed_days")
        duration_f = float(duration) if _is_number(duration) else None
        elapsed_f = float(elapsed) if _is_number(elapsed) else 0.0
        start = start_date or (date.today() - timedelta(days=int(round(elapsed_f))))
        if duration_f is None:
            return {"start": start.isoformat(), "planned": None, "p10": None, "p50": None, "p90": None}

        def add(days: float) -> str:
            return (start + timedelta(days=int(round(duration_f + max(days, 0.0))))).isoformat()

        return {
            "start": start.isoformat(),
            "planned": (start + timedelta(days=int(round(duration_f)))).isoformat(),
            "p10": add(p10),
            "p50": add(p50),
            "p90": add(p90),
        }

    def _assemble_prediction(
        self,
        raw: dict[str, Any],
        scored: dict[str, Any],
        idx: int,
        drivers: list[dict[str, Any]],
    ) -> dict[str, Any]:
        proba = float(scored["proba"][idx])
        point = float(scored["pred"][idx])
        p10 = float(scored["p10"][idx])
        p50 = float(scored["p50"][idx])
        p90 = float(scored["p90"][idx])
        dates = self._completion_dates(raw, parse_start_date(raw.get("start_date")), p10, p50, p90)
        # Single source of truth: P50 is the primary expected delay and forecast finish.
        # The regressor point estimate is kept only as a labelled diagnostic.
        return {
            "delay_probability": round(proba, 4),
            "delay_probability_pct": round(proba * 100.0, 1),
            "risk_tier": self.risk_tier(proba),
            "p10_days": round(p10, 1),
            "p50_days": round(p50, 1),
            "p90_days": round(p90, 1),
            "point_model_days": round(point, 1),
            "predicted_delay_days": round(p50, 1),
            "start_date": dates["start"],
            "planned_completion_date": dates["planned"],
            "forecast_completion_date": dates["p50"],
            "predicted_completion_date": dates["p50"],
            "p10_completion_date": dates["p10"],
            "p50_completion_date": dates["p50"],
            "p90_completion_date": dates["p90"],
            "drivers": drivers,
            "model_version": self.model_version,
        }

    def predict(self, raw: dict[str, Any]) -> dict[str, Any]:
        frame = pd.DataFrame([{col: raw.get(col) for col in F.RAW_FEATURES}], columns=F.RAW_FEATURES)
        scored = self.score_frame(frame)
        drivers = self.drivers_for_frame(scored["X_full"], k=5)[0]
        return self._assemble_prediction(raw, scored, 0, drivers)

    # ---------------------------------------------------------------- simulation
    @staticmethod
    def apply_adjustments(raw: dict[str, Any], adjustments: dict[str, Any]) -> dict[str, Any]:
        out = dict(raw)

        def num(key: str) -> float:
            v = out.get(key)
            return float(v) if _is_number(v) else 0.0

        worker_pct = float(adjustments.get("worker_change_pct") or 0.0)
        if worker_pct:
            out["worker_count"] = max(1.0, round(num("worker_count") * (1.0 + worker_pct / 100.0), 1))

        avail_delta = float(adjustments.get("material_availability_delta_pp") or 0.0)
        if avail_delta:
            out["material_availability_pct"] = float(np.clip(num("material_availability_pct") + avail_delta, 0.0, 100.0))

        delivery_delta = float(adjustments.get("material_delivery_delay_delta_days") or 0.0)
        if delivery_delta:
            out["material_delivery_delay_days"] = float(max(0.0, num("material_delivery_delay_days") + delivery_delta))

        equip_delta = float(adjustments.get("equipment_utilization_delta_pp") or 0.0)
        if equip_delta:
            out["equipment_utilization_pct"] = float(np.clip(num("equipment_utilization_pct") + equip_delta, 0.0, 100.0))

        rain_pct = float(adjustments.get("rainfall_change_pct") or 0.0)
        if rain_pct:
            out["rainfall_mm"] = float(max(0.0, num("rainfall_mm") * (1.0 + rain_pct / 100.0)))

        return out

    def simulate(self, project: dict[str, Any], adjustments: dict[str, Any]) -> dict[str, Any]:
        raw = {col: project.get(col) for col in F.RAW_FEATURES}
        raw["start_date"] = project.get("start_date")
        adjusted_raw = self.apply_adjustments(raw, adjustments)

        frame = pd.DataFrame([raw, adjusted_raw], columns=[*F.RAW_FEATURES, "start_date"])
        scored = self.score_frame(frame)
        drivers = self.drivers_for_frame(scored["X_full"], k=5)

        baseline = self._assemble_prediction(raw, scored, 0, drivers[0])
        adjusted = self._assemble_prediction(adjusted_raw, scored, 1, drivers[1])
        base_prob = baseline["delay_probability"]
        adj_prob = adjusted["delay_probability"]
        p50_delta = round(adjusted["p50_days"] - baseline["p50_days"], 1)
        delta = {
            "risk_delta_pp": round((adj_prob - base_prob) * 100.0, 1),
            "risk_delta_pct": round((adj_prob - base_prob) / max(base_prob, 1e-4) * 100.0, 1),
            "delay_delta_days": p50_delta,
            "p50_delta_days": p50_delta,
            "p90_delta_days": round(adjusted["p90_days"] - baseline["p90_days"], 1),
            "tier_before": baseline["risk_tier"],
            "tier_after": adjusted["risk_tier"],
            "improved": bool(adj_prob < base_prob or p50_delta < 0),
        }
        return {
            "baseline": baseline,
            "adjusted": adjusted,
            "delta": delta,
            "adjustments": adjustments,
            "adjusted_inputs": {
                key: adjusted_raw.get(key)
                for key in (
                    "worker_count",
                    "material_availability_pct",
                    "material_delivery_delay_days",
                    "equipment_utilization_pct",
                    "rainfall_mm",
                )
            },
            "model_version": self.model_version,
        }
