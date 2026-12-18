"""Train, evaluate and persist the SitePulse AI delay-prediction models.

Run from /backend:
    python -m ml.train
    python -m ml.train --data ../data/sample_construction_delays.csv
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

from ml import data_loader as DL
from ml import evaluate as EV
from ml import features as F

MODEL_VERSION = "1.2.0"
SEED = 42
SOURCE_FEATURES = F.MODEL_INPUTS  # raw + derived + categorical = explanation units
RISK_TIERS = {"low_max": 0.35, "high_min": 0.65}
QUANTILES = [("p10", 0.10), ("p50", 0.50), ("p90", 0.90)]
ARTIFACTS = DL.ARTIFACTS_DIR


# ------------------------------------------------------------------ model zoo
def classification_specs() -> list[tuple[str, str, str, Any]]:
    return [
        (
            "baseline",
            "Logistic Regression",
            "Baseline",
            LogisticRegression(max_iter=3000, C=1.0, solver="lbfgs"),
        ),
        (
            "random_forest",
            "Random Forest",
            "Bagged Trees",
            RandomForestClassifier(
                n_estimators=400,
                max_depth=12,
                min_samples_leaf=4,
                max_features="sqrt",
                n_jobs=-1,
                random_state=SEED,
            ),
        ),
        (
            "gradient_boosting",
            "XGBoost",
            "Gradient Boosting",
            XGBClassifier(
                n_estimators=450,
                learning_rate=0.04,
                max_depth=4,
                min_child_weight=4,
                subsample=0.85,
                colsample_bytree=0.8,
                reg_lambda=1.5,
                eval_metric="logloss",
                tree_method="hist",
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
    ]


def regression_specs() -> list[tuple[str, str, str, Any]]:
    return [
        ("baseline", "Ridge Regression", "Baseline", Ridge(alpha=1.0)),
        (
            "random_forest",
            "Random Forest",
            "Bagged Trees",
            RandomForestRegressor(
                n_estimators=400,
                max_depth=14,
                min_samples_leaf=3,
                max_features=1.0,
                n_jobs=-1,
                random_state=SEED,
            ),
        ),
        (
            "gradient_boosting",
            "XGBoost",
            "Gradient Boosting",
            XGBRegressor(
                n_estimators=450,
                learning_rate=0.04,
                max_depth=4,
                min_child_weight=4,
                subsample=0.85,
                colsample_bytree=0.8,
                reg_lambda=1.5,
                eval_metric="rmse",
                tree_method="hist",
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
    ]


def fit_pipeline(estimator, X: pd.DataFrame, y: pd.Series) -> Pipeline:
    pipe = Pipeline(
        steps=[
            ("pre", F.build_preprocessor()),
            ("model", estimator),
        ]
    )
    pipe.fit(X, y)
    return pipe


def risk_tier(probability: float, tiers: dict[str, float] = RISK_TIERS) -> str:
    if probability >= tiers["high_min"]:
        return "High"
    if probability < tiers["low_max"]:
        return "Low"
    return "Medium"


def _clean_scalar(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return str(v)


# -------------------------------------------------------------------- portfolio
def build_portfolio(
    test_df: pd.DataFrame,
    proba: np.ndarray,
    reg_pred: np.ndarray,
    per_tier: int = 8,
) -> list[dict[str, Any]]:
    t = test_df.copy()
    t["_proba"] = proba
    t["_tier"] = [risk_tier(float(p)) for p in proba]
    t = t.sort_values(["project_id", "elapsed_days", "report_date"], kind="mergesort")
    latest = t.groupby("project_id", sort=False).tail(1).copy()

    mid = (RISK_TIERS["low_max"] + RISK_TIERS["high_min"]) / 2.0
    selections: list[pd.DataFrame] = []
    high = latest[latest["_tier"] == "High"].sort_values("_proba", ascending=False)
    medium = latest[latest["_tier"] == "Medium"].assign(_dist=lambda d: (d["_proba"] - mid).abs()).sort_values(["_dist", "_proba"], ascending=[True, False])
    low = latest[latest["_tier"] == "Low"].sort_values("_proba", ascending=True)
    selections.extend([high.head(per_tier), medium.head(per_tier), low.head(per_tier)])
    picked = pd.concat(selections)
    chosen_ids = picked["project_id"].tolist()
    # Fill up if a tier had fewer rows than requested.
    if len(chosen_ids) < per_tier * 3:
        remaining = latest[~latest["project_id"].isin(chosen_ids)].sort_values("_proba", ascending=False)
        chosen_ids.extend(remaining["project_id"].head(per_tier * 3 - len(chosen_ids)).tolist())

    entries: list[dict[str, Any]] = []
    for pid in chosen_ids:
        rows = t[t["project_id"] == pid].sort_values(["elapsed_days", "report_date"], kind="mergesort")
        if rows.empty:
            continue
        last = rows.iloc[-1]
        elapsed = float(last["elapsed_days"]) if pd.notna(last["elapsed_days"]) else 0.0
        duration = float(last["planned_duration_days"]) if pd.notna(last["planned_duration_days"]) else 0.0
        report_date = pd.to_datetime(last["report_date"], errors="coerce")
        start_dt = pd.to_datetime(last["start_date"], errors="coerce") if "start_date" in rows.columns else pd.NaT
        if pd.isna(start_dt):
            base_report = report_date if pd.notna(report_date) else pd.Timestamp(date.today())
            start_dt = base_report - timedelta(days=int(elapsed))
        start_dt = start_dt.normalize()
        delay = int(round(float(last[F.TARGET_REGRESSION]))) if pd.notna(last[F.TARGET_REGRESSION]) else 0
        planned_finish = start_dt + timedelta(days=int(round(duration)))
        actual_finish = planned_finish + timedelta(days=delay)

        inputs = {}
        for col in F.RAW_FEATURES:
            inputs[col] = _clean_scalar(last[col]) if col in last.index else None
        history = []
        for _, h in rows.iterrows():
            history.append(
                {
                    "report_date": None if pd.isna(h.get("report_date")) else str(h["report_date"])[:10],
                    "elapsed_days": _clean_scalar(h.get("elapsed_days")),
                    "planned_progress_pct": _clean_scalar(h.get("planned_progress_pct")),
                    "task_progress_pct": _clean_scalar(h.get("task_progress_pct")),
                }
            )
        name = last.get("project_name")
        entries.append(
            {
                "project_id": str(pid),
                "project_name": str(name) if pd.notna(name) else f"Project {pid}",
                "phase": None if pd.isna(last.get("phase")) else str(last.get("phase")),
                "project_type": None if pd.isna(last.get("project_type")) else str(last.get("project_type")),
                "region": None if pd.isna(last.get("region")) else str(last.get("region")),
                "start_date": start_dt.strftime("%Y-%m-%d"),
                "report_date": None if pd.isna(last.get("report_date")) else str(last.get("report_date"))[:10],
                "planned_duration_days": duration,
                "elapsed_days": elapsed,
                "planned_finish_date": planned_finish.strftime("%Y-%m-%d"),
                "actual_finish_date": actual_finish.strftime("%Y-%m-%d"),
                "true_delay_days": delay,
                "true_is_delayed": int(last[F.TARGET_CLASSIFICATION]),
                "inputs": inputs,
                "history": history,
            }
        )
    entries.sort(key=lambda e: (e["start_date"], e["project_id"]))
    return entries


# ------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser(description="Train SitePulse AI models and write artifacts.")
    parser.add_argument("--data", type=str, default=None, help="Path to a CSV dataset (optional)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of projects held out for testing")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed")
    args = parser.parse_args()

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("=" * 70)
    print("SitePulse AI - training pipeline")
    print("=" * 70)

    # 1. Data ---------------------------------------------------------------
    df, audit, dataset_info = DL.load_training_data(args.data)
    print(f"[data] source={dataset_info['source']} file={dataset_info['file']} rows={len(df):,} projects={df['project_id'].nunique():,}")
    print(f"[data] rules applied: " + (", ".join(f"{r['rule']} x{r['count']}" for r in audit["rules_applied"]) or "none"))

    # 2. Leakage-free split ---------------------------------------------------
    groups = df["project_id"].astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    train_idx, test_idx = next(splitter.split(df, groups=groups))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    overlap = len(set(train_df["project_id"]) & set(test_df["project_id"]))
    assert overlap == 0, "Group split leaked a project across train/test"

    X_train_raw = train_df[F.RAW_FEATURES].copy()
    X_test_raw = test_df[F.RAW_FEATURES].copy()
    X_train = F.build_feature_frame(X_train_raw)
    X_test = F.build_feature_frame(X_test_raw)
    y_cls_train = train_df[F.TARGET_CLASSIFICATION].astype(int)
    y_cls_test = test_df[F.TARGET_CLASSIFICATION].astype(int)
    y_reg_train = train_df[F.TARGET_REGRESSION].astype(float)
    y_reg_test = test_df[F.TARGET_REGRESSION].astype(float)

    assert not set(F.DROPPED_FROM_X) & set(X_train.columns), "Leakage columns found in X"
    print(f"[split] GroupShuffleSplit by project_id | train={len(train_df):,} rows/{train_df['project_id'].nunique():,} projects | test={len(test_df):,} rows/{test_df['project_id'].nunique():,} projects | overlap={overlap}")

    delayed_test_mask = y_cls_test.to_numpy().astype(int) == 1
    split_info = {
        "method": "GroupShuffleSplit by project_id",
        "test_size": args.test_size,
        "seed": args.seed,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_projects": int(train_df["project_id"].nunique()),
        "test_projects": int(test_df["project_id"].nunique()),
        "group_overlap": int(overlap),
        "delayed_test_rows": int(delayed_test_mask.sum()),
        "on_time_test_rows": int((~delayed_test_mask).sum()),
    }
    audit["split"] = split_info
    audit["leakage"]["final_feature_columns"] = list(F.MODEL_INPUTS)
    audit["leakage"]["verified_absent_from_X"] = list(F.DROPPED_FROM_X)

    # 3. Task A - classification ------------------------------------------------
    print("\n[Task A] Classification: is_delayed")
    clf_models: dict[str, dict[str, Any]] = {}
    clf_pipelines: dict[str, Pipeline] = {}
    clf_probas: dict[str, np.ndarray] = {}
    for key, display_name, family, estimator in classification_specs():
        started = time.time()
        pipe = fit_pipeline(estimator, X_train, y_cls_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        m = EV.classification_metrics(y_cls_test.to_numpy(), proba, threshold=0.5)
        cm = EV.confusion_matrix_dict(y_cls_test.to_numpy(), proba, threshold=0.5)
        clf_pipelines[key] = pipe
        clf_probas[key] = proba
        clf_models[key] = {
            "display_name": display_name,
            "family": family,
            "metrics": m,
            "confusion_matrix": cm,
            "train_seconds": round(time.time() - started, 2),
        }
        print(f"  {display_name:<20} ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} F1={m['f1']:.4f} Precision={m['precision']:.4f} Recall={m['recall']:.4f} Brier={m['brier']:.4f} ({clf_models[key]['train_seconds']}s)")

    # Selection rule: best PR-AUC, but a gap under 0.005 counts as a tie and is broken by
    # ROC-AUC, then lower Brier. This avoids splitting hairs on the third decimal between
    # a bagged forest and boosting, and favours the better-calibrated (and faster to
    # explain) model when two models perform the same.
    best_pr_auc = max(m["metrics"]["pr_auc"] for m in clf_models.values())
    near_best = [k for k, m in clf_models.items() if best_pr_auc - m["metrics"]["pr_auc"] <= 0.005]
    best_clf_key = max(
        near_best,
        key=lambda k: (clf_models[k]["metrics"]["roc_auc"], -clf_models[k]["metrics"]["brier"]),
    )
    best_clf_pipe = clf_pipelines[best_clf_key]
    best_clf_proba = clf_probas[best_clf_key]
    print(f"  -> Best classifier: {clf_models[best_clf_key]['display_name']} ({best_clf_key})")

    # 4. Task B - regression -----------------------------------------------------
    print("\n[Task B] Regression: delay_days")
    reg_models: dict[str, dict[str, Any]] = {}
    reg_pipelines: dict[str, Pipeline] = {}
    reg_preds: dict[str, np.ndarray] = {}
    for key, display_name, family, estimator in regression_specs():
        started = time.time()
        pipe = fit_pipeline(estimator, X_train, y_reg_train)
        pred = np.clip(pipe.predict(X_test), 0.0, None)
        m = EV.regression_metrics(y_reg_test.to_numpy(), pred, delayed_mask=delayed_test_mask)
        reg_pipelines[key] = pipe
        reg_preds[key] = pred
        reg_models[key] = {
            "display_name": display_name,
            "family": family,
            "metrics": m,
            "train_seconds": round(time.time() - started, 2),
        }
        print(f"  {display_name:<20} MAE={m['mae']:.3f} days (delayed-only {m.get('mae_delayed_only', float('nan')):.3f}) RMSE={m['rmse']:.3f} days R2={m['r2']:.4f} ({reg_models[key]['train_seconds']}s)")

    best_reg_key = min(reg_models, key=lambda k: (reg_models[k]["metrics"]["mae"], reg_models[k]["metrics"]["rmse"]))
    best_reg_pipe = reg_pipelines[best_reg_key]
    best_reg_pred = reg_preds[best_reg_key]
    print(f"  -> Best regressor: {reg_models[best_reg_key]['display_name']} ({best_reg_key})")

    # 5. Quantile regression (uncertainty intervals) -----------------------------
    print("\n[Uncertainty] Quantile regression (GradientBoostingRegressor, quantile loss)")
    quantile_pipes: dict[str, Pipeline] = {}
    quantile_preds: dict[str, np.ndarray] = {}
    quantile_times: dict[str, float] = {}
    for name, alpha in QUANTILES:
        started = time.time()
        q_estimator = GradientBoostingRegressor(
            loss="quantile",
            alpha=alpha,
            n_estimators=350,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=20,
            subsample=0.85,
            random_state=args.seed,
        )
        pipe = fit_pipeline(q_estimator, X_train, y_reg_train)
        quantile_pipes[name] = pipe
        quantile_preds[name] = np.clip(pipe.predict(X_test), 0.0, None)
        quantile_times[name] = round(time.time() - started, 2)
    # Enforce monotonic intervals P10 <= P50 <= P90, then score the sorted values.
    ordered = np.sort(np.vstack([quantile_preds["p10"], quantile_preds["p50"], quantile_preds["p90"]]), axis=0)
    quantile_preds = {"p10": ordered[0], "p50": ordered[1], "p90": ordered[2]}
    y_reg_arr = y_reg_test.to_numpy()
    quantile_report: dict[str, Any] = {}
    for name, alpha in QUANTILES:
        qm = EV.quantile_metrics(y_reg_arr, quantile_preds[name], alpha)
        quantile_report[name] = {**qm, "train_seconds": quantile_times[name]}
        print(f"  {name.upper()} (alpha={alpha:.2f}) pinball={qm['pinball_loss']:.3f} MAE={qm['mae']:.3f} ({quantile_times[name]}s)")
    coverage = float(np.mean((y_reg_arr >= quantile_preds["p10"]) & (y_reg_arr <= quantile_preds["p90"])))
    avg_width = float(np.mean(quantile_preds["p90"] - quantile_preds["p10"]))
    quantile_report.update(
        {
            "method": "GradientBoostingRegressor(loss='quantile') per quantile",
            "coverage_p10_p90": round(coverage, 4),
            "target_coverage": 0.80,
            "avg_interval_width_days": round(avg_width, 3),
            "p50_metrics": {k: quantile_report["p50"][k] for k in ("mae", "pinball_loss")},
        }
    )
    print(f"  -> P10-P90 coverage={coverage * 100:.1f}% (target 80%) | mean width={avg_width:.1f} days")

    # 6. Explainability (SHAP) ---------------------------------------------------
    print("\n[Explainability] SHAP global importance on held-out test sample")
    _, source_map = F.map_transformed_features(best_clf_pipe.named_steps["pre"])
    n_sample = min(900, len(X_test_raw))
    rng = np.random.default_rng(args.seed)
    sample_idx = np.sort(rng.choice(len(X_test_raw), size=n_sample, replace=False))
    X_sample_full = X_test.iloc[sample_idx].reset_index(drop=True)

    clf_shap = EV.shap_contributions(best_clf_pipe, X_sample_full, source_map, SOURCE_FEATURES)
    reg_shap = EV.shap_contributions(best_reg_pipe, X_sample_full, source_map, SOURCE_FEATURES)
    importance_risk = EV.global_importance(clf_shap["phi_prob_agg"], X_sample_full, SOURCE_FEATURES, scale=100.0)
    importance_days = EV.global_importance(reg_shap["phi_agg"], X_sample_full, SOURCE_FEATURES, scale=1.0)
    print("  Top risk drivers (% points): " + ", ".join(f"{r['label']} {r['importance']:.1f}" for r in importance_risk[:5]))
    print("  Top delay drivers (days):    " + ", ".join(f"{r['label']} {r['importance']:.2f}" for r in importance_days[:5]))

    # 7. Curves & diagnostics ------------------------------------------------------
    y_cls_arr = y_cls_test.to_numpy()
    scatter_idx = np.sort(rng.choice(len(y_reg_arr), size=min(400, len(y_reg_arr)), replace=False))
    curves = {
        "roc": EV.roc_curve_points(y_cls_arr, best_clf_proba),
        "pr": EV.pr_curve_points(y_cls_arr, best_clf_proba),
        "calibration": EV.calibration_points(y_cls_arr, best_clf_proba, n_bins=10),
        "regression_scatter": [
            {"actual": round(float(y_reg_arr[i]), 1), "predicted": round(float(best_reg_pred[i]), 1)}
            for i in scatter_idx
        ],
        "for_model": {"classification": best_clf_key, "regression": best_reg_key},
    }

    # 8. Portfolio for the Overview timeline (held-out projects) -------------------
    portfolio = build_portfolio(test_df, best_clf_proba, best_reg_pred, per_tier=8)
    # Tier counts come from the probabilities of the selected latest rows.
    latest_test = test_df.assign(_p=best_clf_proba).sort_values(["project_id", "elapsed_days"]).groupby("project_id").tail(1)
    tier_counts: dict[str, int] = {"Low": 0, "Medium": 0, "High": 0}
    for pid in {e["project_id"] for e in portfolio}:
        row = latest_test.loc[latest_test["project_id"] == pid, "_p"]
        if len(row):
            tier_counts[risk_tier(float(row.iloc[0]))] += 1
    print(f"\n[Portfolio] {len(portfolio)} held-out projects -> tiers {tier_counts}")

    # 9. Persist artifacts -----------------------------------------------------------
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    joblib.dump(best_clf_pipe, ARTIFACTS / "classifier.joblib", compress=3)
    joblib.dump(best_reg_pipe, ARTIFACTS / "regressor.joblib", compress=3)
    for name, _ in QUANTILES:
        joblib.dump(quantile_pipes[name], ARTIFACTS / f"quantile_{name}.joblib", compress=3)

    best_clf_metrics = clf_models[best_clf_key]["metrics"]
    best_reg_metrics = reg_models[best_reg_key]["metrics"]

    metrics: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "risk_tiers": RISK_TIERS,
        "thresholds": {"classification": 0.5, **RISK_TIERS},
        "classification": {
            "best": best_clf_key,
            "target": F.TARGET_CLASSIFICATION,
            "models": clf_models,
        },
        "regression": {
            "best": best_reg_key,
            "target": F.TARGET_REGRESSION,
            "models": reg_models,
            "quantile": quantile_report,
        },
        "curves": curves,
        "feature_importance": {"risk": importance_risk, "days": importance_days, "unit": {"risk": "% points", "days": "days"}},
        "data_audit": audit,
        "dataset": {
            "source": dataset_info["source"],
            "file": dataset_info["file"],
            "rows": int(len(df)),
            "projects": int(df["project_id"].nunique()),
        },
        "best_summary": {
            "classification": {"key": best_clf_key, "name": clf_models[best_clf_key]["display_name"], **best_clf_metrics},
            "regression": {"key": best_reg_key, "name": reg_models[best_reg_key]["display_name"], **best_reg_metrics},
        },
    }

    transformed_names, _ = F.map_transformed_features(best_clf_pipe.named_steps["pre"])
    feature_metadata: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "dataset": dataset_info,
        "targets": {
            "classification": F.TARGET_CLASSIFICATION,
            "regression": F.TARGET_REGRESSION,
            "delay_flag_rule": "is_delayed = delay_days > max(5, 2.5% of planned duration) when supplied by the dataset",
        },
        "raw_features": F.RAW_FEATURES,
        "raw_numeric": F.RAW_NUMERIC,
        "raw_categorical": F.RAW_CATEGORICAL,
        "derived_features": F.DERIVED_NUMERIC,
        "model_numeric": F.MODEL_NUMERIC,
        "source_features": SOURCE_FEATURES,
        "transformed_feature_names": transformed_names,
        "transformed_source_map": source_map,
        "categorical_levels": audit["categorical_levels"],
        "feature_labels": F.FEATURE_LABELS,
        "risk_tiers": RISK_TIERS,
        "classification_threshold": 0.5,
        "best_models": {
            "classification": {"key": best_clf_key, "name": clf_models[best_clf_key]["display_name"]},
            "regression": {"key": best_reg_key, "name": reg_models[best_reg_key]["display_name"]},
        },
        "artifacts": {
            "classifier": "classifier.joblib",
            "regressor": "regressor.joblib",
            "quantile_p10": "quantile_p10.joblib",
            "quantile_p50": "quantile_p50.joblib",
            "quantile_p90": "quantile_p90.joblib",
            "metrics": "metrics.json",
            "portfolio": "portfolio.json",
        },
        "training": {
            "rows": int(len(df)),
            "projects": int(df["project_id"].nunique()),
            "features_in": len(F.RAW_FEATURES),
            "features_derived": len(F.DERIVED_NUMERIC),
            "transformed_columns": len(transformed_names),
            "split": split_info,
        },
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "shap": shap.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "audit": audit,
    }

    portfolio_doc = {"generated_at": trained_at, "count": len(portfolio), "tier_counts": tier_counts, "projects": portfolio}
    (ARTIFACTS / "metrics.json").write_text(json.dumps(EV.to_py(metrics), indent=2), encoding="utf-8")
    (ARTIFACTS / "feature_metadata.json").write_text(json.dumps(EV.to_py(feature_metadata), indent=2), encoding="utf-8")
    (ARTIFACTS / "portfolio.json").write_text(json.dumps(EV.to_py(portfolio_doc), indent=2), encoding="utf-8")

    # Cache test predictions for the standalone evaluation report.
    joblib.dump(
        {
            "y_cls": y_cls_arr,
            "y_reg": y_reg_arr,
            "clf_probas": clf_probas,
            "reg_preds": {**reg_preds, "p10": quantile_preds["p10"], "p50": quantile_preds["p50"], "p90": quantile_preds["p90"]},
            "best": {"classification": best_clf_key, "regression": best_reg_key},
        },
        ARTIFACTS / "test_predictions.joblib",
        compress=3,
    )

    print(f"\nArtifacts saved to {ARTIFACTS}")
    print(f"Best classifier: {clf_models[best_clf_key]['display_name']} (PR-AUC {best_clf_metrics['pr_auc']:.3f}, ROC-AUC {best_clf_metrics['roc_auc']:.3f}, Brier {best_clf_metrics['brier']:.3f})")
    print(f"Best regressor : {reg_models[best_reg_key]['display_name']} (MAE {best_reg_metrics['mae']:.2f} d, RMSE {best_reg_metrics['rmse']:.2f} d, R2 {best_reg_metrics['r2']:.3f})")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
