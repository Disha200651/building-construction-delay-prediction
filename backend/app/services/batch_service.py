"""CSV batch scoring: decoding (BOM-safe), schema validation, warnings and report export."""
from __future__ import annotations

import io
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.services.model_service import ModelService, parse_start_date
from ml import data_loader as DL
from ml import features as F

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_ROWS = 5000
REQUIRED_COLUMNS = list(F.RAW_FEATURES)
OPTIONAL_COLUMNS = ["project_id", "project_name", "start_date"]
MAX_ROW_ISSUES = 25

TEMPLATE_COLUMNS = [*OPTIONAL_COLUMNS, *REQUIRED_COLUMNS]
TEMPLATE_ROWS: list[dict[str, Any]] = [
    {
        "project_id": "DEMO-001", "project_name": "Ganga Commercial Tower", "start_date": "2025-03-03",
        "phase": "Structure", "project_type": "Commercial", "region": "Mumbai",
        "budget": 92000000, "actual_spend": 41000000, "planned_duration_days": 300, "elapsed_days": 150,
        "worker_count": 148, "planned_workers": 160, "material_availability_pct": 96.5,
        "material_delivery_delay_days": 1.5, "temperature_c": 29.0, "humidity_pct": 78.0, "rainfall_mm": 12.0,
        "equipment_utilization_pct": 92.0, "task_progress_pct": 46.5, "planned_progress_pct": 49.0,
    },
    {
        "project_id": "DEMO-002", "project_name": "Lotus Residential Enclave", "start_date": "2025-01-15",
        "phase": "MEP", "project_type": "Residential", "region": "Delhi NCR",
        "budget": 64000000, "actual_spend": 41200000, "planned_duration_days": 260, "elapsed_days": 170,
        "worker_count": 96, "planned_workers": 110, "material_availability_pct": 88.0,
        "material_delivery_delay_days": 6.0, "temperature_c": 14.0, "humidity_pct": 74.0, "rainfall_mm": 38.0,
        "equipment_utilization_pct": 78.0, "task_progress_pct": 58.0, "planned_progress_pct": 64.5,
    },
    {
        "project_id": "DEMO-003", "project_name": "Kaveri River Bridge", "start_date": "2024-11-04",
        "phase": "Structure", "project_type": "Infrastructure", "region": "Chennai",
        "budget": 187500000, "actual_spend": 139000000, "planned_duration_days": 420, "elapsed_days": 310,
        "worker_count": 132, "planned_workers": 210, "material_availability_pct": 71.5,
        "material_delivery_delay_days": 14.0, "temperature_c": 31.0, "humidity_pct": 86.0, "rainfall_mm": 96.0,
        "equipment_utilization_pct": 61.0, "task_progress_pct": 55.2, "planned_progress_pct": 71.0,
    },
    {
        "project_id": "DEMO-004", "project_name": "Deccan Medical College", "start_date": "2025-05-20",
        "phase": "MEP", "project_type": "Institutional", "region": "Bengaluru",
        "budget": 113000000, "actual_spend": 58500000, "planned_duration_days": 340, "elapsed_days": 190,
        "worker_count": 150, "planned_workers": 158, "material_availability_pct": 84.0,
        "material_delivery_delay_days": 9.0, "temperature_c": 33.0, "humidity_pct": 80.0, "rainfall_mm": 124.0,
        "equipment_utilization_pct": 70.0, "task_progress_pct": 43.0, "planned_progress_pct": 52.0,
    },
]

EXPORT_COLUMNS = [
    "Row", "Project ID", "Project Name", "Phase", "Project Type", "Region", "Risk Tier",
    "Delay Probability (%)", "Predicted Delay (days)", "P10 (days)", "P50 (days)", "P90 (days)",
    "Planned Completion", "Predicted Completion", "P50 Completion", "P90 Completion",
    "Top Driver 1", "Top Driver 2", "Top Driver 3",
]


class BatchValidationError(ValueError):
    def __init__(self, message: str, errors: list[dict[str, Any]] | None = None, status_code: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.errors = errors or []
        self.status_code = status_code


# ------------------------------------------------------------------ template
def build_template_csv() -> str:
    lines = [",".join(TEMPLATE_COLUMNS)]
    for row in TEMPLATE_ROWS:
        values = []
        for col in TEMPLATE_COLUMNS:
            v = row.get(col, "")
            text = "" if v is None else str(v)
            if any(ch in text for ch in [",", '"', "\n"]):
                text = '"' + text.replace('"', '""') + '"'
            values.append(text)
        lines.append(",".join(values))
    return "\n".join(lines) + "\n"


# -------------------------------------------------------------------- decode
def decode_csv(content: bytes) -> tuple[str, list[dict[str, Any]]]:
    notes: list[dict[str, Any]] = []
    if content is None or len(content.strip()) == 0:
        raise BatchValidationError("The CSV file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise BatchValidationError("CSV is larger than 5 MB. Split the file and upload it in parts.", status_code=413)
    if b"\x00" in content[:4096]:
        raise BatchValidationError("This file looks binary, not CSV text. Upload a .csv file.")

    for encoding, note in (("utf-8-sig", None), ("cp1252", "File was not valid UTF-8. Decoded with Windows-1252 instead.")):
        try:
            text = content.decode(encoding)
            if note:
                notes.append({"level": "warning", "message": note, "count": 1})
            return text, notes
        except UnicodeDecodeError:
            continue
    raise BatchValidationError("Could not decode the CSV. Save it as UTF-8 (with or without BOM) and retry.")


# ---------------------------------------------------------------- validation
def score_batch_csv(registry: ModelService, content: bytes, filename: str) -> dict[str, Any]:
    """Validate, repair and score an uploaded CSV. Returns the JSON payload plus report CSV."""
    text, warnings = decode_csv(content)
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, skip_blank_lines=True)
    except Exception as exc:
        raise BatchValidationError(f"CSV parse error: {exc}") from exc

    df = DL.normalize_columns(df)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed:") and str(c) != ""]]
    if len(df) == 0:
        raise BatchValidationError("CSV has a header row but no data rows.")

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise BatchValidationError(
            "Missing required columns: " + ", ".join(missing_cols),
            errors=[{"field": col, "message": "Required column is missing"} for col in missing_cols],
        )
    if len(df) > MAX_ROWS:
        raise BatchValidationError(f"CSV has {len(df):,} rows. The limit is {MAX_ROWS:,} rows per upload.")

    total_rows = int(len(df))
    issues: list[dict[str, Any]] = []

    def add_issue(row_number: int, field: str, issue: str, action: str) -> None:
        if len(issues) < MAX_ROW_ISSUES:
            issues.append({"row": row_number, "field": field, "issue": issue, "action": action})

    ignored = [c for c in df.columns if c not in REQUIRED_COLUMNS + OPTIONAL_COLUMNS]
    if ignored:
        target_cols = [c for c in ignored if c in F.TARGET_LEAKAGE_COLUMNS]
        other = [c for c in ignored if c not in F.TARGET_LEAKAGE_COLUMNS]
        if target_cols:
            warnings.append(
                {
                    "level": "info",
                    "message": "Target columns ignored for leakage-safe scoring: " + ", ".join(target_cols) + ".",
                    "count": len(target_cols),
                }
            )
        if other:
            warnings.append(
                {"level": "info", "message": "Extra columns ignored: " + ", ".join(other[:8]) + (", ..." if len(other) > 8 else "") + ".", "count": len(other)}
            )

    # ---- numeric coercion
    non_numeric_counts: dict[str, int] = {}
    for col in F.RAW_NUMERIC:
        original = df[col]
        raw_str = original.astype("string").str.strip()
        blank = original.isna() | raw_str.isin(["", "nan", "NaN", "None", "null", "NA", "N/A"])
        cleaned = (
            raw_str.str.replace(",", "", regex=False)
            .str.replace("₹", "", regex=False)
            .str.replace("%", "", regex=False)
            .str.replace(" ", "", regex=False)
        )
        numeric = pd.to_numeric(cleaned, errors="coerce")
        bad = (~blank) & numeric.isna()
        if bad.any():
            non_numeric_counts[col] = int(bad.sum())
            for idx in df.index[bad][:5]:
                add_issue(int(idx) + 2, col, f"Non-numeric value '{original.loc[idx]}'", "Treated as missing and imputed")
        numeric = numeric.astype(float)
        numeric[blank | bad] = np.nan
        df[col] = numeric
    if non_numeric_counts:
        warnings.append(
            {
                "level": "warning",
                "message": "Non-numeric cells were treated as missing: "
                + ", ".join(f"{c} ({n})" for c, n in non_numeric_counts.items())
                + ".",
                "count": int(sum(non_numeric_counts.values())),
            }
        )

    # ---- domain range repairs (same rules as training hygiene)
    def fix(rule: str, message: str, mask: pd.Series, action) -> None:
        count = int(mask.sum())
        if count == 0:
            return
        for idx in df.index[mask][:5]:
            add_issue(int(idx) + 2, rule, message, action[1])
        df.loc[mask, rule] = action[0](df.loc[mask, rule])
        warnings.append(
            {"level": "warning", "message": f"{rule}: {count} value(s) {message} -> {action[1]}.", "count": count}
        )

    neg_budget = df["budget"] < 0
    fix("budget", "below 0", neg_budget, (lambda s: s.abs(), "absolute value used"))
    zero_budget = df["budget"] == 0
    fix("budget", "equal to 0", zero_budget, (lambda s: pd.Series(np.nan, index=s.index), "set to missing and imputed"))
    bad_dur = df["planned_duration_days"] <= 0
    fix("planned_duration_days", "<= 0", bad_dur, (lambda s: pd.Series(np.nan, index=s.index), "set to missing and imputed"))
    neg_elapsed = df["elapsed_days"] < 0
    fix("elapsed_days", "below 0", neg_elapsed, (lambda s: s.abs(), "absolute value used"))
    bad_workers = df["planned_workers"] <= 0
    fix("planned_workers", "<= 0", bad_workers, (lambda s: pd.Series(np.nan, index=s.index), "set to missing and imputed"))
    neg_workers = df["worker_count"] < 0
    fix("worker_count", "below 0", neg_workers, (lambda s: s.abs(), "absolute value used"))
    neg_spend = df["actual_spend"] < 0
    fix("actual_spend", "below 0", neg_spend, (lambda s: s.abs(), "absolute value used"))
    neg_delivery = df["material_delivery_delay_days"] < 0
    fix("material_delivery_delay_days", "below 0", neg_delivery, (lambda s: pd.Series(np.nan, index=s.index), "set to missing and imputed"))
    neg_rain = df["rainfall_mm"] < 0
    fix("rainfall_mm", "below 0", neg_rain, (lambda s: pd.Series(0.0, index=s.index), "clipped to 0"))
    bad_temp = (df["temperature_c"] < -60) | (df["temperature_c"] > 60)
    fix("temperature_c", "outside [-60, 60] C", bad_temp, (lambda s: pd.Series(np.nan, index=s.index), "set to missing and imputed"))
    for col in F.PERCENT_COLUMNS:
        over = df[col] > 100
        fix(col, "above 100", over, (lambda s: pd.Series(100.0, index=s.index), "clipped to 100"))
        below = df[col] < 0
        fix(col, "below 0", below, (lambda s: pd.Series(0.0, index=s.index), "clipped to 0"))

    # ---- categorical hygiene
    known_levels: dict[str, list[str]] = registry.metadata.get("categorical_levels", {})
    for col in F.RAW_CATEGORICAL:
        s = df[col].astype("string").str.strip()
        s = s.mask(s.isin(["", "nan", "NaN", "None", "null", "NA", "N/A"]))
        known = set(known_levels.get(col, []))
        unknown = s.dropna()[~s.dropna().isin(known)] if known else s.dropna()
        if len(unknown):
            samples = sorted(set(unknown.tolist()))[:4]
            warnings.append(
                {
                    "level": "info",
                    "message": f"{col}: unknown value(s) {', '.join(samples)}{' ...' if len(set(unknown)) > 4 else ''} encoded as unknown.",
                    "count": int(len(unknown)),
                }
            )
        df[col] = s.astype("object")

    # ---- missing cells (imputed inside the training pipelines)
    numeric_missing = {c: int(df[c].isna().sum()) for c in F.RAW_NUMERIC if int(df[c].isna().sum()) > 0}
    if numeric_missing:
        total_missing = int(sum(numeric_missing.values()))
        warnings.append(
            {
                "level": "warning",
                "message": f"{total_missing} missing numeric cell(s) imputed with training medians: "
                + ", ".join(f"{c} ({n})" for c, n in sorted(numeric_missing.items(), key=lambda kv: -kv[1])[:8])
                + ".",
                "count": total_missing,
            }
        )
    cat_missing = {c: int(df[c].isna().sum()) for c in F.RAW_CATEGORICAL if int(df[c].isna().sum()) > 0}
    if cat_missing:
        total_missing = int(sum(cat_missing.values()))
        warnings.append(
            {
                "level": "warning",
                "message": f"{total_missing} missing categorical cell(s) imputed with training mode: "
                + ", ".join(f"{c} ({n})" for c, n in cat_missing.items())
                + ".",
                "count": total_missing,
            }
        )

    # ---- rows with no usable numeric input cannot be scored
    no_numeric = df[F.RAW_NUMERIC].isna().all(axis=1)
    invalid_positions = set(int(p) for p in np.where(no_numeric.to_numpy())[0])
    for pos in sorted(invalid_positions):
        add_issue(pos + 2, "row", "All numeric inputs are empty or invalid", "Row skipped")
    if len(invalid_positions) == total_rows:
        raise BatchValidationError(
            "No rows could be scored: every row has empty or invalid numeric inputs.", errors=issues
        )
    if invalid_positions:
        warnings.append(
            {"level": "warning", "message": f"{len(invalid_positions)} row(s) skipped because all numeric inputs were empty or invalid.", "count": len(invalid_positions)}
        )

    # ---- score
    scored = registry.score_frame(df[F.RAW_FEATURES])
    drivers = registry.drivers_for_frame(scored["X_full"], k=3)

    rows: list[dict[str, Any]] = []
    for pos in range(total_rows):
        if pos in invalid_positions:
            continue
        idx = df.index[pos]
        src = df.iloc[pos]
        proba = float(scored["proba"][pos])
        pred = float(scored["pred"][pos])
        p10 = float(scored["p10"][pos])
        p50 = float(scored["p50"][pos])
        p90 = float(scored["p90"][pos])
        raw_vals = {
            col: (None if pd.isna(src[col]) else (float(src[col]) if col in F.RAW_NUMERIC else str(src[col])))
            for col in F.RAW_FEATURES
        }
        start = parse_start_date(src.get("start_date"))
        dates = ModelService._completion_dates(raw_vals, start, p10, p50, p90)
        top = drivers[pos]
        project_id = src.get("project_id")
        project_name = src.get("project_name")
        clean_name = str(project_name).strip() if isinstance(project_name, str) and project_name.strip() else f"Row {pos + 1}"
        project_input = {
            **raw_vals,
            "project_name": clean_name,
            "start_date": start.isoformat() if start else None,
        }
        row_number = pos + 2  # header is row 1
        rows.append(
            {
                "row_number": row_number,
                "project_id": str(project_id).strip() if isinstance(project_id, str) and project_id.strip() else f"ROW-{pos + 1:05d}",
                "project_name": clean_name,
                "phase": raw_vals["phase"],
                "project_type": raw_vals["project_type"],
                "region": raw_vals["region"],
                "delay_probability": round(proba, 4),
                "delay_probability_pct": round(proba * 100.0, 1),
                "risk_tier": registry.risk_tier(proba),
                "p10_days": round(p10, 1),
                "p50_days": round(p50, 1),
                "p90_days": round(p90, 1),
                "point_model_days": round(pred, 1),
                "predicted_delay_days": round(p50, 1),
                "planned_completion_date": dates["planned"],
                "forecast_completion_date": dates["p50"],
                "predicted_completion_date": dates["p50"],
                "p10_completion_date": dates["p10"],
                "p50_completion_date": dates["p50"],
                "p90_completion_date": dates["p90"],
                "top_driver": top[0]["text"] if top else "",
                "top_drivers": top,
                "model_version": registry.model_version,
                "project_input": project_input,
            }
        )

    risk_counts = {"Low": 0, "Medium": 0, "High": 0}
    for r in rows:
        risk_counts[r["risk_tier"]] += 1
    summary = {
        "rows_total": total_rows,
        "rows_scored": len(rows),
        "rows_skipped": total_rows - len(rows),
        "risk_counts": risk_counts,
        "high_risk_share_pct": round(risk_counts["High"] / max(len(rows), 1) * 100.0, 1),
        "avg_predicted_delay_days": round(float(np.mean([r["predicted_delay_days"] for r in rows])), 1),
        "avg_delay_probability_pct": round(float(np.mean([r["delay_probability_pct"] for r in rows])), 1),
        "warnings_count": len(warnings),
    }

    run_id = uuid.uuid4().hex[:12]
    report_df = pd.DataFrame(
        [
            {
                "Row": r["row_number"],
                "Project ID": r["project_id"],
                "Project Name": r["project_name"],
                "Phase": r["phase"],
                "Project Type": r["project_type"],
                "Region": r["region"],
                "Risk Tier": r["risk_tier"],
                "Delay Probability (%)": r["delay_probability_pct"],
                "Predicted Delay (days)": r["predicted_delay_days"],
                "P10 (days)": r["p10_days"],
                "P50 (days)": r["p50_days"],
                "P90 (days)": r["p90_days"],
                "Planned Completion": r["planned_completion_date"],
                "Predicted Completion": r["predicted_completion_date"],
                "P50 Completion": r["p50_completion_date"],
                "P90 Completion": r["p90_completion_date"],
                "Top Driver 1": r["top_drivers"][0]["text"] if len(r["top_drivers"]) > 0 else "",
                "Top Driver 2": r["top_drivers"][1]["text"] if len(r["top_drivers"]) > 1 else "",
                "Top Driver 3": r["top_drivers"][2]["text"] if len(r["top_drivers"]) > 2 else "",
            }
            for r in rows
        ],
        columns=EXPORT_COLUMNS,
    )

    return {
        "run_id": run_id,
        "filename": filename,
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summary,
        "rows": rows,
        "warnings": warnings,
        "issues": issues,
        "columns": [
            "row_number", "project_id", "project_name", "phase", "project_type", "region",
            "delay_probability_pct", "risk_tier", "predicted_delay_days", "p10_days", "p50_days", "p90_days",
            "predicted_completion_date", "top_driver",
        ],
        "report_csv": report_df.to_csv(index=False),
        "model_version": registry.model_version,
    }

