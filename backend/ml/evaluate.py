"""Evaluation metrics, curves, SHAP helpers and a standalone report CLI.

Run from /backend:
    python -m ml.evaluate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

from ml import features as F


# ------------------------------------------------------------------ utilities
def to_py(value: Any) -> Any:
    """Recursively convert numpy / pandas scalars to JSON-safe Python types."""
    if isinstance(value, dict):
        return {str(k): to_py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_py(v) for v in value]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if hasattr(value, "item"):
        return to_py(value.item())
    return value


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


# ------------------------------------------------------------------ metrics
def classification_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    proba = np.clip(np.asarray(proba, dtype=float), 1e-6, 1 - 1e-6)
    labels = (proba >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "f1": round(float(f1_score(y_true, labels, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, labels, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, labels, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        "accuracy": round(float((labels == y_true).mean()), 4),
        "threshold": float(threshold),
    }


def confusion_matrix_dict(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict[str, int]:
    y_true = np.asarray(y_true).astype(int)
    labels = (np.asarray(proba) >= threshold).astype(int)
    tn = int(((labels == 0) & (y_true == 0)).sum())
    fp = int(((labels == 1) & (y_true == 0)).sum())
    fn = int(((labels == 0) & (y_true == 1)).sum())
    tp = int(((labels == 1) & (y_true == 1)).sum())
    return {"true_negative": tn, "false_positive": fp, "false_negative": fn, "true_positive": tp}


def regression_metrics(
    y_true: np.ndarray,
    pred: np.ndarray,
    delayed_mask: np.ndarray | None = None,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    out = {
        "mae": round(float(mean_absolute_error(y_true, pred)), 3),
        "rmse": round(float(root_mean_squared_error(y_true, pred)), 3),
        "r2": round(float(r2_score(y_true, pred)), 4),
    }
    if delayed_mask is not None:
        mask = np.asarray(delayed_mask, dtype=bool)
        if mask.any():
            out["mae_delayed_only"] = round(float(mean_absolute_error(y_true[mask], pred[mask])), 3)
    return out


def quantile_metrics(y_true: np.ndarray, pred: np.ndarray, alpha: float) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    diff = y_true - pred
    pinball = np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff))
    return {"quantile": float(alpha), "pinball_loss": round(float(pinball), 3), "mae": round(float(np.mean(np.abs(diff))), 3)}


# -------------------------------------------------------------------- curves
def _downsample(points: list[dict[str, float]], max_points: int = 70) -> list[dict[str, float]]:
    if len(points) <= max_points:
        return points
    idx = np.unique(np.linspace(0, len(points) - 1, max_points).round().astype(int))
    return [points[i] for i in idx]


def roc_curve_points(y_true: np.ndarray, proba: np.ndarray) -> list[dict[str, float]]:
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(np.asarray(y_true).astype(int), proba)
    pts = [{"fpr": round(float(f), 4), "tpr": round(float(t), 4)} for f, t in zip(fpr, tpr)]
    return _downsample(pts)


def pr_curve_points(y_true: np.ndarray, proba: np.ndarray) -> list[dict[str, float]]:
    from sklearn.metrics import precision_recall_curve

    precision, recall, _ = precision_recall_curve(np.asarray(y_true).astype(int), proba)
    pts = [
        {"recall": round(float(r), 4), "precision": round(float(p), 4)}
        for r, p in zip(recall[::-1], precision[::-1])
    ]
    return _downsample(pts)


def calibration_points(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    y_true = np.asarray(y_true).astype(float)
    proba = np.asarray(proba, dtype=float)
    bins = np.clip((proba * n_bins).astype(int), 0, n_bins - 1)
    points: list[dict[str, float]] = []
    for b in range(n_bins):
        mask = bins == b
        if mask.sum() == 0:
            continue
        points.append(
            {
                "mean_predicted": round(float(proba[mask].mean()), 4),
                "observed": round(float(y_true[mask].mean()), 4),
                "count": int(mask.sum()),
            }
        )
    return points


# ---------------------------------------------------------------------- SHAP
def _tree_or_linear_shap(pipeline, X_source: pd.DataFrame) -> dict[str, Any]:
    """Compute SHAP values for a fitted Pipeline on raw feature rows.

    Returns phi (rows x transformed features) in the model's additive output space
    (log-odds for classifiers, days for regressors) plus the base value.
    """
    pre = pipeline.named_steps["pre"]
    model = pipeline.named_steps["model"]
    Xt = np.asarray(pre.transform(X_source), dtype=float)
    feature_names = [str(n) for n in pre.get_feature_names_out()]

    is_classifier = hasattr(model, "predict_proba")
    is_linear = hasattr(model, "coef_")

    if is_linear:
        coef = np.asarray(model.coef_).ravel()
        intercept = float(np.asarray(getattr(model, "intercept_", 0.0)).ravel()[0])
        phi = Xt * coef
        base = intercept
    else:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xt)
        base = explainer.expected_value
        if isinstance(sv, list):
            phi = np.asarray(sv[-1], dtype=float)
            if is_classifier and np.ndim(base) > 0:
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
        base = float(np.asarray(base).ravel()[0])

    return {
        "phi": phi,
        "base": float(base),
        "transformed_names": feature_names,
        "is_classifier": is_classifier,
    }


def _aggregate_phi(phi: np.ndarray, source_map: list[str], source_features: list[str]) -> np.ndarray:
    idx_by_feature = {f: [i for i, src in enumerate(source_map) if src == f] for f in source_features}
    out = np.zeros((phi.shape[0], len(source_features)), dtype=float)
    for j, feat in enumerate(source_features):
        cols = idx_by_feature[feat]
        if cols:
            out[:, j] = phi[:, cols].sum(axis=1)
    return out


def shap_contributions(
    pipeline,
    X_source: pd.DataFrame,
    source_map: list[str],
    source_features: list[str],
) -> dict[str, Any]:
    """SHAP values aggregated back to original features.

    For classifiers, also returns probability-space contributions (percentage points):
    phi_prob_i = p - sigmoid(margin - phi_i), which sums approximately to p (minus base probability).
    """
    info = _tree_or_linear_shap(pipeline, X_source)
    phi_raw = info["phi"]
    phi_agg = _aggregate_phi(phi_raw, source_map, source_features)
    result: dict[str, Any] = {
        "phi_agg": phi_agg,
        "base": info["base"],
        "is_classifier": info["is_classifier"],
    }
    if info["is_classifier"]:
        margin = info["base"] + phi_raw.sum(axis=1, keepdims=True)
        p = _sigmoid(margin)
        phi_prob_raw = p - _sigmoid(margin - phi_raw)
        result["phi_prob_agg"] = _aggregate_phi(phi_prob_raw, source_map, source_features)
        result["base_probability"] = float(np.asarray(_sigmoid(info["base"])).ravel()[0])
    return result


def global_importance(
    phi_agg: np.ndarray,
    X_source: pd.DataFrame,
    source_features: list[str],
    scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Mean |SHAP| per source feature, ranked, with direction of influence."""
    mean_abs = np.abs(phi_agg).mean(axis=0)
    mean_signed = phi_agg.mean(axis=0)
    total = float(mean_abs.sum()) or 1.0
    rows: list[dict[str, Any]] = []
    for j, feat in enumerate(source_features):
        direction = "+" if mean_signed[j] >= 0 else "-"
        if feat in X_source.columns:
            x = pd.to_numeric(X_source[feat], errors="coerce")
            if x.notna().sum() > 10 and x.nunique() > 1:
                phi_series = pd.Series(phi_agg[:, j])
                corr = x.corr(phi_series)
                if pd.notna(corr) and abs(corr) > 0.05:
                    direction = "+" if corr > 0 else "-"
        rows.append(
            {
                "feature": feat,
                "label": F.feature_label(feat),
                "importance": round(float(mean_abs[j] * scale), 4),
                "mean_signed": round(float(mean_signed[j] * scale), 4),
                "share_pct": round(float(mean_abs[j] / total * 100.0), 2),
                "direction": direction,
            }
        )
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows


# ----------------------------------------------------------------- CLI report
def _print_table(title: str, rows: list[dict[str, Any]], columns: list[str]) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    header = f"{'Model':<24}" + "".join(f"{c:>16}" for c in columns)
    print(header)
    for r in rows:
        line = f"{r.get('display_name', r.get('model', '')):<24}" + "".join(
            f"{r[c]:>16}" for c in columns
        )
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the SitePulse AI evaluation report from saved artifacts.")
    parser.add_argument("--artifacts", type=str, default=None, help="Artifacts directory (default: ml/artifacts)")
    args = parser.parse_args()

    artifacts = Path(args.artifacts) if args.artifacts else Path(__file__).resolve().parent / "artifacts"
    metrics_path = artifacts / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit("metrics.json not found. Run `python -m ml.train` first.")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    print(f"SitePulse AI - model evaluation ({metrics['trained_at']})")
    print(f"Best classifier : {metrics['classification']['models'][metrics['classification']['best']]['display_name']}")
    print(f"Best regressor  : {metrics['regression']['models'][metrics['regression']['best']]['display_name']}")

    cls_rows = [{"display_name": m["display_name"], **m["metrics"]} for m in metrics["classification"]["models"].values()]
    _print_table(
        "Task A - Classification (is_delayed)",
        cls_rows,
        ["roc_auc", "pr_auc", "f1", "precision", "recall", "brier"],
    )

    reg_rows = [{"display_name": m["display_name"], **m["metrics"]} for m in metrics["regression"]["models"].values()]
    _print_table("Task B - Regression (delay_days)", reg_rows, ["mae", "rmse", "r2"])

    q = metrics["regression"]["quantile"]
    print("\nQuantile uncertainty (P10 / P50 / P90)")
    print("-" * 38)
    print(f"P10-P90 empirical coverage : {q['coverage_p10_p90'] * 100:.1f}% (target 80%)")
    print(f"Average interval width     : {q['avg_interval_width_days']:.1f} days")
    print(f"P50 MAE                    : {q['p50_metrics']['mae']:.2f} days")

    print("\nTop delay drivers (mean |SHAP|, days)")
    print("-" * 36)
    for row in metrics["feature_importance"]["days"][:8]:
        print(f"  {row['label']:<24} {row['importance']:>6.2f} days  ({row['direction']})")

    audit = metrics["data_audit"]
    print("\nData & leakage audit")
    print("-" * 20)
    print(f"Split: {audit['split']['method']} | group overlap: {audit['split']['group_overlap']}")
    print(f"Rows train/test: {audit['split']['train_rows']} / {audit['split']['test_rows']}")
    print(f"Missing cells imputed by pipeline: {audit['missing_cells_imputed_by_pipeline']}")
    print(f"Rules applied: {len(audit['rules_applied'])}")

    report_path = artifacts / "evaluation_report.json"
    report = {
        "trained_at": metrics["trained_at"],
        "best_classifier": metrics["classification"]["best"],
        "best_regressor": metrics["regression"]["best"],
        "classification": cls_rows,
        "regression": reg_rows,
        "quantile": {
            "coverage_p10_p90": q["coverage_p10_p90"],
            "avg_interval_width_days": q["avg_interval_width_days"],
            "p50_mae": q["p50_metrics"]["mae"],
        },
        "top_drivers_days": metrics["feature_importance"]["days"][:8],
    }
    report_path.write_text(json.dumps(to_py(report), indent=2), encoding="utf-8")
    print(f"\nWrote {report_path}")


if __name__ == "__main__":
    main()
