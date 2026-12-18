"""Domain feature engineering and leakage-safe preprocessing for SitePulse AI.

Every transformer that learns from data (median imputer, scaler, one-hot encoder)
lives inside a scikit-learn Pipeline/ColumnTransformer, so it is fit on the
training split only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------- schema
RAW_NUMERIC = [
    "budget",
    "actual_spend",
    "planned_duration_days",
    "elapsed_days",
    "worker_count",
    "planned_workers",
    "material_availability_pct",
    "material_delivery_delay_days",
    "temperature_c",
    "humidity_pct",
    "rainfall_mm",
    "equipment_utilization_pct",
    "task_progress_pct",
    "planned_progress_pct",
]
RAW_CATEGORICAL = ["phase", "project_type", "region"]
RAW_FEATURES = RAW_NUMERIC + RAW_CATEGORICAL

DERIVED_NUMERIC = [
    "progress_gap",
    "schedule_performance_index",
    "cost_burn_ratio",
    "worker_ratio",
    "weather_stress_index",
    "supply_risk_score",
    "resource_efficiency",
]
MODEL_NUMERIC = RAW_NUMERIC + DERIVED_NUMERIC
MODEL_INPUTS = MODEL_NUMERIC + RAW_CATEGORICAL

TARGET_CLASSIFICATION = "is_delayed"
TARGET_REGRESSION = "delay_days"

# Columns that must never enter X: targets / post-completion outcomes.
TARGET_LEAKAGE_COLUMNS = ["is_delayed", "delay_days"]
# Identifier or bookkeeping columns excluded from X.
NON_FEATURE_COLUMNS = ["project_id", "project_name", "start_date", "report_date"]
DROPPED_FROM_X = TARGET_LEAKAGE_COLUMNS + NON_FEATURE_COLUMNS

PERCENT_COLUMNS = [
    "material_availability_pct",
    "humidity_pct",
    "equipment_utilization_pct",
    "task_progress_pct",
    "planned_progress_pct",
]

# Short, plain-language labels used by SHAP explanations and charts.
FEATURE_LABELS = {
    "budget": "Project Budget",
    "actual_spend": "Actual Spend",
    "planned_duration_days": "Planned Duration",
    "elapsed_days": "Elapsed Time",
    "worker_count": "On-site Workers",
    "planned_workers": "Planned Workers",
    "material_availability_pct": "Material Availability",
    "material_delivery_delay_days": "Delivery Delay",
    "temperature_c": "Temperature",
    "humidity_pct": "Humidity",
    "rainfall_mm": "Heavy Rainfall",
    "equipment_utilization_pct": "Equipment Use",
    "task_progress_pct": "Task Progress",
    "planned_progress_pct": "Planned Progress",
    "phase": "Project Phase",
    "project_type": "Project Type",
    "region": "Region",
    "progress_gap": "Progress Gap",
    "schedule_performance_index": "Schedule Pace",
    "cost_burn_ratio": "Cost Burn",
    "worker_ratio": "Workforce vs Plan",
    "weather_stress_index": "Weather Stress",
    "supply_risk_score": "Supply Risk",
    "resource_efficiency": "Resource Efficiency",
}


def feature_label(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " ").title())


# ------------------------------------------------------------ domain features
def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the seven domain features. Pure row-wise math, no fitted state."""
    out = df.copy()
    for col in RAW_NUMERIC:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)

    plan = out["planned_progress_pct"]
    task = out["task_progress_pct"]
    out["progress_gap"] = plan - task
    out["schedule_performance_index"] = task / np.maximum(plan, 1.0)
    out["cost_burn_ratio"] = out["actual_spend"] / np.maximum(out["budget"], 1.0)
    out["worker_ratio"] = out["worker_count"] / np.maximum(out["planned_workers"], 1.0)

    # Weather stress: neutral defaults for missing components so one missing
    # reading does not erase the other two signals.
    rain = out["rainfall_mm"].fillna(0.0)
    temp = out["temperature_c"].fillna(22.0)
    hum = out["humidity_pct"].fillna(60.0)
    rain_stress = (rain / 80.0).clip(lower=0.0, upper=3.0)
    temp_stress = (((temp - 22.0).abs() - 8.0) / 12.0).clip(lower=0.0, upper=2.5)
    hum_stress = ((hum - 70.0) / 25.0).clip(lower=0.0, upper=1.5)
    out["weather_stress_index"] = 0.55 * rain_stress + 0.25 * temp_stress + 0.20 * hum_stress

    out["supply_risk_score"] = (100.0 - out["material_availability_pct"]) * (
        1.0 + out["material_delivery_delay_days"]
    )
    out["resource_efficiency"] = out["equipment_utilization_pct"] * out["worker_ratio"]
    return out


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a frame with KEEPER columns ordered as MODEL_INPUTS (derived added)."""
    out = add_domain_features(df)
    for col in RAW_CATEGORICAL:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = out[col].astype("object").where(out[col].notna(), np.nan)
    return out[MODEL_INPUTS].copy()


# ------------------------------------------------------------- preprocessing
def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, MODEL_NUMERIC),
            ("cat", categorical_pipe, RAW_CATEGORICAL),
        ],
        remainder="drop",
    )


def map_transformed_features(preprocessor: ColumnTransformer) -> tuple[list[str], list[str]]:
    """Map each transformed column (num__*, missingindicator_*, cat__*) to its source feature."""
    names = [str(n) for n in preprocessor.get_feature_names_out()]
    mapping: list[str] = []
    for name in names:
        if name.startswith("num__"):
            rest = name[len("num__"):]
            if rest.startswith("missingindicator_"):
                rest = rest[len("missingindicator_"):]
            mapping.append(rest)
        elif name.startswith("cat__"):
            rest = name[len("cat__"):]
            for cat in RAW_CATEGORICAL:
                if rest.startswith(cat + "_"):
                    mapping.append(cat)
                    break
            else:  # pragma: no cover - defensive
                mapping.append(rest)
        else:  # pragma: no cover - defensive
            mapping.append(name)
    return names, mapping

