"""Dataset loading, column normalisation, data hygiene and audit reporting."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml import features as F

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
SAMPLE_FILE = DATA_DIR / "sample_construction_delays.csv"

# Files that may hold a downloaded Kaggle CSV (searched before the fallback sample).
KAGGLE_CANDIDATES = [
    "construction_project_performance.csv",
    "construction_project_performance_dataset.csv",
    "kaggle_construction.csv",
]
KAGGLE_DIR = DATA_DIR / "kaggle"


class DataError(ValueError):
    """Raised when a dataset cannot be used for training or scoring."""


# ------------------------------------------------------------ column aliases
def _norm_column(name: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(name).lower())).strip()


COLUMN_ALIASES: dict[str, str] = {
    # canonical names
    **{_norm_column(c): c for c in [*F.RAW_FEATURES, *F.TARGET_LEAKAGE_COLUMNS, *F.NON_FEATURE_COLUMNS]},
    # common Kaggle / spreadsheet variants
    "id": "project_id",
    "project id": "project_id",
    "project code": "project_id",
    "name": "project_name",
    "project name": "project_name",
    "project title": "project_name",
    "start date": "start_date",
    "start": "start_date",
    "report date": "report_date",
    "snapshot date": "report_date",
    "date": "report_date",
    "stage": "phase",
    "project stage": "phase",
    "project phase": "phase",
    "type": "project_type",
    "project type": "project_type",
    "sector": "project_type",
    "location": "region",
    "area": "region",
    "budget inr": "budget",
    "budget rs": "budget",
    "total budget": "budget",
    "estimated budget": "budget",
    "project budget": "budget",
    "actual cost": "actual_spend",
    "actual spend inr": "actual_spend",
    "actual spend rs": "actual_spend",
    "spend": "actual_spend",
    "spent": "actual_spend",
    "cost to date": "actual_spend",
    "planned duration": "planned_duration_days",
    "planned duration days": "planned_duration_days",
    "planned days": "planned_duration_days",
    "duration days": "planned_duration_days",
    "planned duration in days": "planned_duration_days",
    "elapsed": "elapsed_days",
    "elapsed days": "elapsed_days",
    "days elapsed": "elapsed_days",
    "workers": "worker_count",
    "worker count": "worker_count",
    "actual workers": "worker_count",
    "workforce": "worker_count",
    "planned workforce": "planned_workers",
    "planned worker count": "planned_workers",
    "material availability": "material_availability_pct",
    "material availability pct": "material_availability_pct",
    "material availability percent": "material_availability_pct",
    "material delay days": "material_delivery_delay_days",
    "delivery delay days": "material_delivery_delay_days",
    "material delivery delay": "material_delivery_delay_days",
    "temperature": "temperature_c",
    "temperature c": "temperature_c",
    "temperature celsius": "temperature_c",
    "temp c": "temperature_c",
    "humidity": "humidity_pct",
    "humidity pct": "humidity_pct",
    "humidity percent": "humidity_pct",
    "rainfall": "rainfall_mm",
    "rainfall mm": "rainfall_mm",
    "rain mm": "rainfall_mm",
    "precipitation mm": "rainfall_mm",
    "equipment utilization": "equipment_utilization_pct",
    "equipment utilization pct": "equipment_utilization_pct",
    "equipment utilization percent": "equipment_utilization_pct",
    "task progress": "task_progress_pct",
    "task progress pct": "task_progress_pct",
    "actual progress": "task_progress_pct",
    "actual progress pct": "task_progress_pct",
    "planned progress": "planned_progress_pct",
    "planned progress pct": "planned_progress_pct",
    "delayed": "is_delayed",
    "is delayed": "is_delayed",
    "delay flag": "is_delayed",
    "delay in days": "delay_days",
    "days delayed": "delay_days",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to canonical names when a known alias matches."""
    rename: dict[Any, str] = {}
    used: set[str] = set()
    for col in df.columns:
        target = COLUMN_ALIASES.get(_norm_column(col))
        if target and target not in used:
            rename[col] = target
            used.add(target)
    return df.rename(columns=rename)


# --------------------------------------------------------------- data loading
def _ensure_sample_dataset() -> Path:
    if not SAMPLE_FILE.exists():
        sys.path.insert(0, str(DATA_DIR))
        try:
            from generate_sample_data import generate_dataset  # type: ignore

            SAMPLE_FILE.parent.mkdir(parents=True, exist_ok=True)
            generate_dataset().to_csv(SAMPLE_FILE, index=False, encoding="utf-8")
        finally:
            if sys.path and sys.path[0] == str(DATA_DIR):
                sys.path.pop(0)
    return SAMPLE_FILE


def find_dataset_file(preferred: str | Path | None = None) -> tuple[Path, str]:
    """Locate the Kaggle CSV slot first, then fall back to the generated sample."""
    if preferred:
        path = Path(preferred)
        if not path.exists():
            raise DataError(f"Dataset file not found: {path}")
        return path, "csv-upload"

    candidates: list[Path] = []
    for name in KAGGLE_CANDIDATES:
        candidates.append(DATA_DIR / name)
    if KAGGLE_DIR.exists():
        candidates.extend(sorted(KAGGLE_DIR.glob("*.csv")))
    # Any other CSV dropped in /data (except the fallback sample) counts as the Kaggle slot.
    for path in sorted(DATA_DIR.glob("*.csv")):
        if path.name != SAMPLE_FILE.name:
            candidates.append(path)
    for path in candidates:
        if path.exists():
            return path, "kaggle-csv"
    return _ensure_sample_dataset(), "synthetic-fallback"


def read_csv_safely(path: Path) -> pd.DataFrame:
    """Read UTF-8 (with BOM support) and fall back to cp1252 for legacy exports."""
    try:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        try:
            return pd.read_csv(path, encoding="cp1252", low_memory=False)
        except Exception as exc:  # pragma: no cover - defensive
            raise DataError(f"Could not decode CSV '{path.name}': {exc}") from exc
    except Exception as exc:
        raise DataError(f"Could not parse CSV '{path.name}': {exc}") from exc


# ------------------------------------------------------------------- hygiene
def _is_missing(series: pd.Series) -> pd.Series:
    return series.isna() | series.astype("string").str.strip().isin(["", "nan", "NaN", "None", "null", "NA", "N/A"])


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and repair a training dataframe. Rules are deterministic (no fitted state)."""
    if df is None or len(df) == 0:
        raise DataError("Dataset is empty.")

    df = normalize_columns(df).copy()
    rules: list[dict[str, Any]] = []
    audit: dict[str, Any] = {"rows_input": int(len(df)), "rules_applied": rules}

    missing_required = [c for c in [*F.RAW_NUMERIC, *F.RAW_CATEGORICAL] if c not in df.columns]
    if missing_required:
        raise DataError("Dataset is missing required columns: " + ", ".join(missing_required))

    if F.TARGET_CLASSIFICATION not in df.columns and F.TARGET_REGRESSION not in df.columns:
        raise DataError(
            "Dataset needs a target column: 'delay_days' and/or 'is_delayed'."
        )

    # Bookkeeping columns (helpful, not required for training).
    if "project_id" not in df.columns:
        df["project_id"] = [f"ROW-{i + 1:05d}" for i in range(len(df))]
    for col in ("project_name", "start_date", "report_date"):
        if col not in df.columns:
            df[col] = np.nan

    audit["missing_cells_input"] = int(df[[*F.RAW_NUMERIC, *F.RAW_CATEGORICAL]].isna().sum().sum())

    def add_rule(rule: str, count: int, action: str) -> None:
        if count > 0:
            rules.append({"rule": rule, "count": int(count), "action": action})

    # Numeric coercion.
    coerced = 0
    for col in F.RAW_NUMERIC + [c for c in F.TARGET_LEAKAGE_COLUMNS if c in df.columns]:
        before_missing = int(_is_missing(df[col]).sum())
        values = pd.to_numeric(df[col], errors="coerce")
        after_missing = int(values.isna().sum())
        coerced += max(0, after_missing - before_missing)
        df[col] = values.astype(float)
    add_rule("non_numeric_cells", coerced, "coerced to missing (imputed later)")

    # Categorical hygiene.
    for col in F.RAW_CATEGORICAL:
        as_str = df[col].astype("string").str.strip()
        as_str = as_str.mask(as_str.isin(["", "nan", "NaN", "None", "null", "NA", "N/A"]))
        df[col] = as_str.astype("object")

    # Duplicate rows.
    dup_mask = df.duplicated(subset=["project_id", "elapsed_days", *F.RAW_NUMERIC], keep="first") if "elapsed_days" in df else df.duplicated()
    duplicates_removed = int(dup_mask.sum())
    if duplicates_removed:
        df = df.loc[~dup_mask].reset_index(drop=True)
    add_rule("duplicate_rows", duplicates_removed, "removed")

    # Budget: negative -> absolute value; zero -> missing.
    neg_budget = int((df["budget"] < 0).sum())
    df.loc[df["budget"] < 0, "budget"] = df.loc[df["budget"] < 0, "budget"].abs()
    add_rule("negative_budget", neg_budget, "absolute value used")
    zero_budget = int((df["budget"] == 0).sum())
    df.loc[df["budget"] == 0, "budget"] = np.nan
    add_rule("zero_budget", zero_budget, "set to missing (median imputed)")

    # Planned duration: negative -> absolute value; zero -> missing.
    neg_duration = int((df["planned_duration_days"] < 0).sum())
    df.loc[df["planned_duration_days"] < 0, "planned_duration_days"] = df.loc[df["planned_duration_days"] < 0, "planned_duration_days"].abs()
    add_rule("negative_planned_duration", neg_duration, "absolute value used")
    zero_duration = int((df["planned_duration_days"] == 0).sum())
    df.loc[df["planned_duration_days"] == 0, "planned_duration_days"] = np.nan
    add_rule("zero_planned_duration", zero_duration, "set to missing (median imputed)")

    # Elapsed days.
    neg_elapsed = int((df["elapsed_days"] < 0).sum())
    df.loc[df["elapsed_days"] < 0, "elapsed_days"] = df.loc[df["elapsed_days"] < 0, "elapsed_days"].abs()
    add_rule("negative_elapsed_days", neg_elapsed, "absolute value used")

    # Spend / delays / rainfall cannot be negative.
    neg_spend = int((df["actual_spend"] < 0).sum())
    df.loc[df["actual_spend"] < 0, "actual_spend"] = df.loc[df["actual_spend"] < 0, "actual_spend"].abs()
    add_rule("negative_actual_spend", neg_spend, "absolute value used")
    neg_delivery = int((df["material_delivery_delay_days"] < 0).sum())
    df.loc[df["material_delivery_delay_days"] < 0, "material_delivery_delay_days"] = np.nan
    add_rule("negative_delivery_delay", neg_delivery, "set to missing (median imputed)")
    neg_rain = int((df["rainfall_mm"] < 0).sum())
    df.loc[df["rainfall_mm"] < 0, "rainfall_mm"] = 0.0
    add_rule("negative_rainfall", neg_rain, "clipped to 0")

    # Percent columns must stay inside [0, 100].
    pct_over = 0
    pct_below = 0
    for col in F.PERCENT_COLUMNS:
        over = int((df[col] > 100).sum())
        below = int((df[col] < 0).sum())
        if over:
            df.loc[df[col] > 100, col] = 100.0
        if below:
            df.loc[df[col] < 0, col] = 0.0
        pct_over += over
        pct_below += below
    add_rule("percent_value_over_100", pct_over, "clipped to 100")
    add_rule("percent_value_below_0", pct_below, "clipped to 0")
    audit["percent_over_100_fixed"] = pct_over
    audit["percent_below_0_fixed"] = pct_below

    # Workers.
    bad_workers = int((df["planned_workers"] <= 0).sum())
    df.loc[df["planned_workers"] <= 0, "planned_workers"] = np.nan
    add_rule("nonpositive_planned_workers", bad_workers, "set to missing (median imputed)")
    neg_workers = int((df["worker_count"] < 0).sum())
    df.loc[df["worker_count"] < 0, "worker_count"] = df.loc[df["worker_count"] < 0, "worker_count"].abs()
    add_rule("negative_worker_count", neg_workers, "absolute value used")

    # Temperature outside a plausible site range -> missing.
    bad_temp = int(((df["temperature_c"] < -60) | (df["temperature_c"] > 60)).sum())
    df.loc[(df["temperature_c"] < -60) | (df["temperature_c"] > 60), "temperature_c"] = np.nan
    add_rule("temperature_out_of_range", bad_temp, "set to missing (median imputed)")

    # Targets.
    if F.TARGET_REGRESSION in df.columns:
        neg_delay = int((df[F.TARGET_REGRESSION] < 0).sum())
        df.loc[df[F.TARGET_REGRESSION] < 0, F.TARGET_REGRESSION] = df.loc[df[F.TARGET_REGRESSION] < 0, F.TARGET_REGRESSION].abs()
        add_rule("negative_delay_days", neg_delay, "absolute value used")
        df[F.TARGET_REGRESSION] = df[F.TARGET_REGRESSION].round().clip(lower=0)

    if F.TARGET_CLASSIFICATION not in df.columns:
        duration = df["planned_duration_days"]
        threshold = np.maximum(5.0, 0.025 * duration.fillna(duration.median()))
        df[F.TARGET_CLASSIFICATION] = (df[F.TARGET_REGRESSION] > threshold).astype(float)
        audit["derived_classification_target"] = "delay_days > max(5, 2.5% of planned duration)"
    else:
        df[F.TARGET_CLASSIFICATION] = pd.to_numeric(df[F.TARGET_CLASSIFICATION], errors="coerce")
        # Accept probability / boolean style labels too.
        if df[F.TARGET_CLASSIFICATION].dropna().isin([0, 1]).all() is False:
            if df[F.TARGET_CLASSIFICATION].dropna().between(0, 1).all():
                df[F.TARGET_CLASSIFICATION] = (df[F.TARGET_CLASSIFICATION] >= 0.5).astype(float)
            else:
                df[F.TARGET_CLASSIFICATION] = df[F.TARGET_CLASSIFICATION].clip(0, 1).round()

    before = len(df)
    df = df.dropna(subset=[F.TARGET_REGRESSION, F.TARGET_CLASSIFICATION]).reset_index(drop=True)
    audit["rows_dropped_missing_target"] = int(before - len(df))
    add_rule("rows_with_missing_target", int(before - len(df)), "dropped")

    if len(df) == 0:
        raise DataError("No rows left after removing rows with a missing target.")

    if "report_date" in df.columns:
        parsed = pd.to_datetime(df["report_date"], errors="coerce")
        df["report_date"] = parsed.dt.strftime("%Y-%m-%d")
    if "start_date" in df.columns:
        parsed = pd.to_datetime(df["start_date"], errors="coerce")
        df["start_date"] = parsed.dt.strftime("%Y-%m-%d")

    audit["rows_clean"] = int(len(df))
    audit["projects_total"] = int(df["project_id"].nunique())
    audit["duplicates_removed"] = duplicates_removed
    audit["negative_budget_fixed"] = neg_budget
    audit["nonpositive_duration_fixed"] = zero_duration
    audit["negative_elapsed_fixed"] = neg_elapsed
    missing_by_col = {
        col: int(n)
        for col, n in df[[*F.RAW_NUMERIC, *F.RAW_CATEGORICAL]].isna().sum().items()
        if int(n) > 0
    }
    audit["missing_by_column"] = missing_by_col
    audit["missing_cells_imputed_by_pipeline"] = int(sum(missing_by_col.values()))
    audit["categorical_levels"] = {
        col: sorted(str(v) for v in df[col].dropna().unique().tolist()) for col in F.RAW_CATEGORICAL
    }
    delay_series = df[F.TARGET_REGRESSION]
    audit["target"] = {
        "classification": F.TARGET_CLASSIFICATION,
        "regression": F.TARGET_REGRESSION,
        "delayed_share_pct": round(float(df[F.TARGET_CLASSIFICATION].mean() * 100.0), 2),
        "delay_days_mean": round(float(delay_series.mean()), 2),
        "delay_days_median": round(float(delay_series.median()), 2),
        "delay_days_zero_share_pct": round(float((delay_series <= 0).mean() * 100.0), 2),
        "delay_days_zero_count": int((delay_series <= 0).sum()),
    }
    audit["leakage"] = {
        "dropped_columns": list(F.DROPPED_FROM_X),
        "reason": "Targets (is_delayed, delay_days) and identifier/date columns are excluded from X.",
    }
    return df, audit


# ------------------------------------------------------------------ entrypoint
def load_training_data(preferred: str | Path | None = None) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load the dataset (Kaggle slot -> fallback sample) and return cleaned data + audit."""
    path, source = find_dataset_file(preferred)
    raw = read_csv_safely(path)
    clean, audit = clean_dataframe(raw)
    audit["dataset_source"] = source
    audit["dataset_file"] = path.name
    audit["dataset_path"] = str(path)
    info = {"path": str(path), "file": path.name, "source": source}
    return clean, audit, info
