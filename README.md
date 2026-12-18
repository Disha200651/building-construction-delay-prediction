# SitePulse AI — Building Construction Delay Prediction (India)

A full-stack platform that predicts construction project delay risk, expected delay days with P10–P90 uncertainty bounds, and per-project SHAP drivers. It is built around Indian sites: budgets in rupees (₹, shown in lakh and crore), Indian metro regions, and a monsoon climate profile. Every number in the UI comes from trained scikit-learn / XGBoost models served by a FastAPI backend.

## Stack

- **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy + SQLite
- **ML pipeline:** pandas, numpy, scikit-learn, XGBoost, quantile Gradient Boosting, SHAP, joblib
- **Frontend:** React + Vite + TypeScript, Recharts, Lucide icons

## Quick start (Windows PowerShell)

Run the commands from the repository root.

```powershell
# 1. Install Python dependencies (once)
pip install -r requirements.txt

# 2. Train models and write artifacts (once; also generates the fallback sample data)
cd backend
python -m ml.train
python -m ml.evaluate       # optional: print the evaluation report

# 3. Start the API (http://127.0.0.1:8010, docs at /docs)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8010
```

Open a second PowerShell window:

```powershell
# 4. Start the React dashboard (http://127.0.0.1:5183)
cd frontend
npm install
npm run dev
```

Ports `8010` (API) and `5183` (UI) are used by default so they do not collide with common ports `8000` / `5173`. The Vite dev server proxies `/api` to `http://127.0.0.1:8010` (override with `$env:VITE_API_TARGET`).

### Regenerate sample data (optional)

```powershell
python data/generate_sample_data.py --projects 2600 --seed 42
```

## Dataset and Kaggle slot

The bundled dataset covers 8 Indian metro regions (Mumbai, Delhi NCR, Bengaluru, Chennai, Hyderabad, Kolkata, Ahmedabad, Pune), Indian site names (`IND-00001`, "Ganga Commercial Tower"), and project budgets in INR. Training uses the first CSV found in this order:

1. `data/construction_project_performance.csv` (or `data/kaggle/*.csv`, or any other CSV placed in `data/`)
2. Fallback synthetic dataset `data/sample_construction_delays.csv`, generated automatically by `data/generate_sample_data.py`

Common column aliases are normalized automatically (for example `Budget (INR)`, `Actual Cost`, `Actual Progress (%)`, `Delay (Days)`). Budgets and spend are in INR. Required inputs: `phase`, `project_type`, `region` and the 14 numeric fields (`budget`, `actual_spend`, `planned_duration_days`, `elapsed_days`, `worker_count`, `planned_workers`, `material_availability_pct`, `material_delivery_delay_days`, `temperature_c`, `humidity_pct`, `rainfall_mm`, `equipment_utilization_pct`, `task_progress_pct`, `planned_progress_pct`). Targets: `is_delayed`, `delay_days`. If a Kaggle file has only `delay_days`, `is_delayed` is derived as `delay_days > max(5, 2.5% of planned duration)`.

## ML pipeline

- **Hygiene:** detects negative budgets/durations/elapsed days, zero durations, percent values outside 0–100, duplicates, non-numeric cells and missing targets. All repairs are counted and written to the audit block.
- **Feature engineering (`backend/ml/features.py`):** `progress_gap`, `schedule_performance_index`, `cost_burn_ratio`, `worker_ratio`, `weather_stress_index`, `supply_risk_score`, `resource_efficiency`.
- **Leakage guard:** `is_delayed`, `delay_days`, IDs and dates are dropped from `X`; an assertion verifies no leakage column is present.
- **Split:** `GroupShuffleSplit` by `project_id` (80/20, seed 42). No project appears in both splits.
- **Preprocessing:** median imputation with missingness indicators + standard scaling for numeric features, most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categoricals — all fit on the training split only.
- **Dual-task training:** Logistic Regression / Random Forest / XGBoost for classification; Ridge / Random Forest / XGBoost for regression; Gradient Boosting quantile regressors for P10 / P50 / P90.
- **Explainability:** SHAP values from the classifier (probability points) and regressor (days), aggregated to the original 24 model inputs for global and per-row drivers.

### Holdout results (fallback sample, 5,887 rows / 2,600 projects, 51.8% delayed, mean delay 16.0 days)

The best classifier is picked by PR-AUC, with gaps under 0.005 treated as a tie and broken by ROC-AUC, then lower Brier. In this run Random Forest and XGBoost tie on PR-AUC (0.9310 vs 0.9303), and XGBoost wins on ROC-AUC and Brier. The best regressor is picked by MAE, then RMSE.

| Classification | ROC-AUC | PR-AUC | F1 | Precision | Recall | Brier |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.909 | 0.919 | 0.839 | 0.839 | 0.839 | 0.121 |
| Random Forest | 0.915 | 0.931 | 0.838 | 0.852 | 0.825 | 0.122 |
| **XGBoost (best)** | **0.915** | **0.930** | **0.838** | **0.863** | **0.815** | **0.118** |

| Regression | MAE all rows (days) | MAE delayed-only (days) | RMSE (days) | R² |
|---|---|---|---|---|
| Ridge | 7.93 | 9.25 | 11.29 | 0.641 |
| Random Forest | 7.41 | 9.31 | 10.69 | 0.678 |
| **XGBoost (best)** | **7.35** | **9.48** | **10.64** | **0.681** |

Target hygiene: 35.5% of `delay_days` values are censored at 0 d (on-time projects are floored at zero). Delayed-only MAE is scored on delayed held-out rows.

Quantile uncertainty: P10–P90 empirical coverage 88.9% (target 80%), mean width 28.2 days, P50 MAE 6.99 days. Top delay drivers: Resource Efficiency, Schedule Pace, Material Availability, Supply Risk, Project Type. All numbers come from `backend/ml/artifacts/metrics.json` and refresh when you retrain.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status + model version |
| GET | `/api/metrics` | Model comparison, curves, confusion matrix, SHAP importance, data audit |
| GET | `/api/overview` | Live portfolio KPIs, Gantt timeline, S-curves, top drivers |
| POST | `/api/predict` | Single-project risk, P10/P50/P90 delay, P50 forecast finish date, point model diagnostic, top 5 SHAP drivers |
| POST | `/api/simulate` | What-if comparison (baseline vs adjusted) with risk and P50 delay deltas |
| POST | `/api/batch-score` | CSV upload scoring (UTF-8/BOM safe, validation warnings, max 5,000 rows / 5 MB) |
| GET | `/api/batch-score/{run_id}/export` | Download scored CSV report |
| POST | `/api/batch-score/{run_id}/save` | Save every scored row to the tracked portfolio |
| GET | `/api/batch-template` | Sample CSV template with 4 demo rows |
| GET / POST | `/api/projects` | List / save tracked projects in SQLite |
| GET | `/api/scenarios` | List saved what-if scenarios |

Risk tiers: Low `< 35%`, Medium `35–65%`, High `≥ 65%` delay probability.

## Dashboard views

1. **Overview** — KPI cards, two-lane completion Gantt (planned lane; actual/current bar with P10–P90 range and P50 marker), status badges, actual-vs-plan variance, project S-curve, top delay drivers, tracked sites.
2. **Predict & Simulate** — grouped inputs (budget and spend in ₹ with lakh/crore hints), live risk gauge, P50 as primary expected delay with P10–P90 range, SHAP driver chart, one-click mitigation chips (+15 Crew, Expedite Steel -4d, Add Shift), What-If toggle, save to portfolio / scenario.
3. **Batch Scoring** — drag-and-drop CSV (accepts `₹` and comma-formatted numbers), template download, sortable scored table, validation log, CSV and JSON export, save to portfolio.
4. **Model Insights** — classification & regression comparison tables, calibration, actual-vs-predicted scatter with target hygiene note, feature importance, quantile coverage, confusion matrix, ROC/PR curves, data & leakage audit badges.

## Configuration

| Variable | Default | Used by |
|---|---|---|
| `SITEPULSE_DATA_FILE` | auto-detected | Training data path |
| `SITEPULSE_DB` | `backend/sitepulse.db` | SQLite database path |
| `SITEPULSE_CORS_ORIGINS` | ports 5183 and 4173 on localhost / 127.0.0.1 | API CORS |
| `VITE_API_TARGET` | `http://127.0.0.1:8010` | Vite dev proxy target |
| `VITE_API_URL` | empty (same origin) | Frontend API base URL for production builds |

## Project structure

```
backend/
  ml/
    data_loader.py      # Kaggle slot, aliases, hygiene + audit
    features.py         # domain features + ColumnTransformer
    train.py            # split, train, evaluate, SHAP, artifacts
    evaluate.py         # metrics, curves, SHAP helpers, report CLI
    artifacts/          # pipelines, metrics.json, feature_metadata.json, portfolio.json
  app/
    main.py             # FastAPI app + routes
    schemas.py          # Pydantic v2 models
    database.py         # SQLite models
    services/           # model_service, overview_service, batch_service
data/
  generate_sample_data.py
  sample_construction_delays.csv
frontend/
  src/
    pages/              # Overview, PredictSimulate, BatchScoring, ModelInsights
    components/         # Layout, RiskGauge, ShapDrivers, GanttChart, SCurveCard, ui
    api.ts, format.ts, types.ts, index.css
```
