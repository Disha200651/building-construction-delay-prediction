"""Generate a realistic synthetic Indian construction-delay dataset for SitePulse AI.

Budgets are in Indian rupees (INR), regions are Indian metro areas with their own
monsoon and temperature profile, and project names use Indian site naming.
The schema matches common Kaggle "construction project performance" datasets:
one row per project progress report (a project can have 1-4 snapshots).

Targets
-------
delay_days : final delay past the planned duration (integer days, >= 0)
is_delayed : 1 when delay_days > max(5, 2.5% of planned duration)

Run:
    python data/generate_sample_data.py
    python data/generate_sample_data.py --projects 4000 --seed 7 --out data/my.csv
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PHASES = ["Foundation", "Structure", "Envelope", "MEP", "Finishing"]
PROJECT_TYPES = {
    "Residential": 0.30,
    "Commercial": 0.28,
    "Industrial": 0.16,
    "Infrastructure": 0.14,
    "Institutional": 0.12,
}
TYPE_COMPLEXITY = {
    "Residential": 0.0,
    "Commercial": 0.12,
    "Industrial": 0.18,
    "Infrastructure": 0.40,
    "Institutional": 0.24,
}
# Indian metro regions: share of projects, temperature offset (deg C) and
# monsoon rainfall multiplier.
REGIONS = {
    "Mumbai": 0.17,
    "Delhi NCR": 0.18,
    "Bengaluru": 0.14,
    "Chennai": 0.12,
    "Hyderabad": 0.11,
    "Kolkata": 0.10,
    "Ahmedabad": 0.09,
    "Pune": 0.09,
}
REGION_TEMP_OFFSET = {
    "Mumbai": 3.0, "Delhi NCR": 4.0, "Bengaluru": -3.0, "Chennai": 3.5,
    "Hyderabad": 3.0, "Kolkata": 2.0, "Ahmedabad": 4.5, "Pune": 0.5,
}
REGION_RAIN_FACTOR = {
    "Mumbai": 1.55, "Delhi NCR": 0.75, "Bengaluru": 0.95, "Chennai": 1.25,
    "Hyderabad": 0.75, "Kolkata": 1.40, "Ahmedabad": 0.65, "Pune": 1.10,
}

NAME_PREFIXES = [
    "Surya", "Lotus", "Ganga", "Kaveri", "Deccan", "Sahyadri", "Aravalli",
    "Vindhya", "Narmada", "Krishna", "Godavari", "Yamuna", "Ashoka", "Maurya",
    "Chola", "Kalinga", "Meghna", "Rajputana", "Konark", "Trident",
]
NAME_SUFFIXES = {
    "Residential": ["Residency", "Heights", "Enclave", "Homes"],
    "Commercial": ["Tower", "Business Hub", "Plaza", "IT Park"],
    "Industrial": ["Works", "Plant", "Logistics Park", "Depot"],
    "Infrastructure": ["Bridge", "Metro Corridor", "Flyover", "Waterworks"],
    "Institutional": ["Campus", "Medical College", "Library", "Civic Centre"],
}

CSV_COLUMNS = [
    "project_id", "project_name", "start_date", "report_date", "phase", "project_type",
    "region", "budget", "actual_spend", "planned_duration_days", "elapsed_days",
    "worker_count", "planned_workers", "material_availability_pct",
    "material_delivery_delay_days", "temperature_c", "humidity_pct", "rainfall_mm",
    "equipment_utilization_pct", "task_progress_pct", "planned_progress_pct",
    "is_delayed", "delay_days",
]

# Missing-value injection rates (fraction of rows set to empty in the CSV).
MISSING_RATES = {
    "actual_spend": 0.020,
    "humidity_pct": 0.020,
    "material_availability_pct": 0.020,
    "worker_count": 0.015,
    "temperature_c": 0.015,
    "equipment_utilization_pct": 0.015,
    "rainfall_mm": 0.015,
    "material_delivery_delay_days": 0.012,
    "task_progress_pct": 0.010,
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def s_curve(fraction: np.ndarray, steepness: float = 7.0) -> np.ndarray:
    """Normalised logistic S-curve: 0 at 0% time, 1 at 100% time."""
    return (_sigmoid((fraction - 0.5) * steepness) - _sigmoid(-0.5 * steepness)) / (
        1.0 - 2.0 * _sigmoid(-0.5 * steepness)
    )


def weather_stress_index(rainfall, temperature, humidity):
    """Domain formula shared with backend/ml/features.py."""
    rain = np.asarray(rainfall, dtype=float)
    temp = np.asarray(temperature, dtype=float)
    hum = np.asarray(humidity, dtype=float)
    rain_stress = np.clip(rain / 80.0, 0.0, 3.0)
    temp_stress = np.clip((np.abs(temp - 22.0) - 8.0) / 12.0, 0.0, 2.5)
    hum_stress = np.clip((hum - 70.0) / 25.0, 0.0, 1.5)
    return 0.55 * rain_stress + 0.25 * temp_stress + 0.20 * hum_stress


def generate_dataset(n_projects: int = 2600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ projects
    project_type = rng.choice(list(PROJECT_TYPES), size=n_projects, p=list(PROJECT_TYPES.values()))
    region = rng.choice(list(REGIONS), size=n_projects, p=list(REGIONS.values()))
    complexity = np.array([TYPE_COMPLEXITY[t] for t in project_type])
    rain_factor = np.array([REGION_RAIN_FACTOR[r] for r in region])
    temp_offset = np.array([REGION_TEMP_OFFSET[r] for r in region])

    planned_duration = np.clip(
        rng.lognormal(mean=np.log(300.0), sigma=0.36, size=n_projects), 95, 720
    ).round().astype(int)
    # Daily site cost in INR (~Rs 1.8-4.2 lakh per day for a mid-size Indian project).
    daily_cost = rng.uniform(180_000, 420_000, n_projects) * (1.0 + 0.35 * complexity)
    budget = np.round(
        planned_duration * daily_cost * rng.lognormal(0.0, 0.12, n_projects) / 10_000.0
    ) * 10_000.0
    planned_workers = np.clip(
        np.round((planned_duration ** 0.36) * rng.uniform(8.0, 22.0, n_projects) * (1.0 + 0.8 * complexity)),
        20,
        650,
    ).astype(int)

    start_offsets = rng.integers(0, 700, n_projects)
    origin = date(2023, 1, 1)
    start_dates = [origin + timedelta(days=int(o)) for o in start_offsets]
    project_ids = [f"IND-{i + 1:05d}" for i in range(n_projects)]
    project_names = [
        f"{NAME_PREFIXES[int(rng.integers(0, len(NAME_PREFIXES)))]} "
        f"{NAME_SUFFIXES[project_type[i]][int(rng.integers(0, 4))]} {i + 1:03d}"
        for i in range(n_projects)
    ]

    # Latent project-level performance drivers.
    latent = rng.normal(0.0, 1.0, n_projects)
    labour_factor = np.clip(rng.normal(0.94, 0.11, n_projects) - 0.055 * latent, 0.52, 1.16)
    supply_bad = rng.beta(1.6, 6.0, n_projects)
    base_availability = np.clip(97.0 - 26.0 * supply_bad + rng.normal(0.0, 2.2, n_projects), 52.0, 100.0)
    base_delivery = np.clip(
        1.6 + 0.42 * (100.0 - base_availability) + rng.normal(0.0, 1.4, n_projects), 0.0, 45.0
    )
    base_equipment = np.clip(
        91.0 - 22.0 * supply_bad - 10.0 * np.maximum(0.0, 0.9 - labour_factor)
        + rng.normal(0.0, 4.5, n_projects),
        38.0,
        99.0,
    )

    # ----------------------------------------------------------------- snapshots
    n_snapshots = rng.choice([1, 2, 3, 4], size=n_projects, p=[0.28, 0.32, 0.25, 0.15])
    proj_idx_parts = []
    time_frac_parts = []
    for i in range(n_projects):
        k = int(n_snapshots[i])
        base = np.linspace(0.20, 0.90, k) if k > 1 else np.array([0.58])
        fractions = np.clip(base + rng.normal(0.0, 0.04, k), 0.09, 0.95)
        fractions.sort()
        proj_idx_parts.append(np.full(k, i))
        time_frac_parts.append(fractions)
    proj_idx = np.concatenate(proj_idx_parts)
    time_frac = np.concatenate(time_frac_parts)
    n_rows = len(proj_idx)

    planned_progress = np.round(s_curve(time_frac) * 100.0, 1)
    elapsed_days = np.maximum(1, np.round(planned_duration[proj_idx] * time_frac)).astype(int)
    report_dates = [start_dates[i] + timedelta(days=int(d)) for i, d in zip(proj_idx, elapsed_days)]
    doy = np.array([d.timetuple().tm_yday for d in report_dates], dtype=float)

    # Indian climate: warm baseline with a pre-monsoon peak (May-June).
    temperature = (
        26.5 + temp_offset[proj_idx]
        + 6.5 * np.sin(2 * np.pi * (doy - 105.0) / 365.0)
        + rng.normal(0.0, 2.2, n_rows)
    )
    season_rain = np.clip(0.7 + 0.65 * np.sin(2 * np.pi * (doy - 140.0) / 365.0), 0.2, 1.5)
    rain_events = rng.gamma(shape=1.5, scale=20.0 * rain_factor[proj_idx] * season_rain)
    rain_events = np.where(rng.random(n_rows) < 0.78, rain_events, 0.0)
    rainfall = np.clip(np.round(rain_events, 1), 0.0, 380.0)
    humidity = np.clip(
        52.0 + 0.30 * rainfall + 9.0 * np.sin(2 * np.pi * (doy - 140.0) / 365.0)
        + 0.6 * temp_offset[proj_idx] + rng.normal(0.0, 7.0, n_rows),
        22.0,
        99.0,
    )
    availability = np.clip(base_availability[proj_idx] + rng.normal(0.0, 3.0, n_rows), 35.0, 100.0)
    delivery_delay = np.clip(base_delivery[proj_idx] + rng.normal(0.0, 1.3, n_rows), 0.0, 60.0)
    equipment = np.clip(base_equipment[proj_idx] + rng.normal(0.0, 3.5, n_rows), 30.0, 99.5)
    worker_count = np.clip(
        np.round(planned_workers[proj_idx] * np.clip(labour_factor[proj_idx] + rng.normal(0.0, 0.05, n_rows), 0.4, 1.25)),
        5,
        None,
    )
    worker_ratio = worker_count / planned_workers[proj_idx]

    # Progress performance: stresses slow the crew down.
    weather_stress = weather_stress_index(rainfall, temperature, humidity)
    perf = (
        1.0
        - 0.34 * np.maximum(0.0, 1.0 - worker_ratio)
        - 0.42 * np.maximum(0.0, 1.0 - availability / 100.0)
        - 0.085 * weather_stress
        - 0.30 * np.maximum(0.0, 1.0 - equipment / 100.0)
        - 0.06 * complexity[proj_idx]
        - 0.035 * np.maximum(latent[proj_idx], 0.0)
        + rng.normal(0.0, 0.035, n_rows)
    )
    perf = np.clip(perf, 0.45, 1.08)
    task_progress = np.clip(np.round(planned_progress * perf, 1), 0.5, 100.0)

    phase = pd.cut(
        planned_progress,
        bins=[0, 15, 45, 65, 85, 101],
        labels=PHASES,
        right=False,
        include_lowest=True,
    ).astype(str)

    progress_gap = np.maximum(0.0, planned_progress - task_progress)
    cost_factor = np.clip(
        1.0 + 0.009 * progress_gap + 0.30 * np.maximum(0.0, 1.0 - availability / 100.0)
        + 0.12 * np.maximum(0.0, 1.0 - worker_ratio) + rng.normal(0.0, 0.025, n_rows),
        0.82,
        1.6,
    )
    actual_spend = np.round(budget[proj_idx] * (task_progress / 100.0) * cost_factor / 1000.0) * 1000.0
    actual_spend = np.minimum(actual_spend, budget[proj_idx] * 1.35)

    df = pd.DataFrame(
        {
            "project_id": np.array(project_ids)[proj_idx],
            "project_name": np.array(project_names)[proj_idx],
            "start_date": [start_dates[i].isoformat() for i in proj_idx],
            "report_date": [d.isoformat() for d in report_dates],
            "phase": phase,
            "project_type": project_type[proj_idx],
            "region": region[proj_idx],
            "budget": budget[proj_idx],
            "actual_spend": actual_spend,
            "planned_duration_days": planned_duration[proj_idx],
            "elapsed_days": elapsed_days,
            "worker_count": worker_count.astype(int),
            "planned_workers": planned_workers[proj_idx],
            "material_availability_pct": np.round(availability, 1),
            "material_delivery_delay_days": np.round(delivery_delay, 1),
            "temperature_c": np.round(temperature, 1),
            "humidity_pct": np.round(humidity, 1),
            "rainfall_mm": rainfall,
            "equipment_utilization_pct": np.round(equipment, 1),
            "task_progress_pct": task_progress,
            "planned_progress_pct": planned_progress,
        }
    )

    # ------------------------------------------------ project-level final outcome
    # The outcome is generated from the latest reported state of each project.
    df["_row"] = np.arange(n_rows)
    latest_per_project = df.sort_values("elapsed_days").groupby("project_id", sort=False)["_row"].last()
    latest_rows = latest_per_project.to_numpy()
    group_keys = latest_per_project.index.to_numpy()
    last = df.iloc[latest_rows]
    last_idx = pd.Series(np.arange(n_projects), index=project_ids).loc[group_keys].to_numpy()
    d_gap = 1.15 * np.maximum(0.0, last["planned_progress_pct"].to_numpy() - last["task_progress_pct"].to_numpy())
    d_labour = 95.0 * np.maximum(0.0, 1.0 - last["worker_count"].to_numpy() / last["planned_workers"].to_numpy())
    d_supply = 1.9 * (100.0 - last["material_availability_pct"].to_numpy()) + 0.85 * last["material_delivery_delay_days"].to_numpy()
    d_equip = 60.0 * np.maximum(0.0, 1.0 - last["equipment_utilization_pct"].to_numpy() / 100.0)
    d_weather = 9.5 * weather_stress_index(last["rainfall_mm"], last["temperature_c"], last["humidity_pct"])
    d_complex = 26.0 * complexity[last_idx]
    noise = rng.normal(0.0, 6.5, n_projects)
    raw_delay = d_gap + d_labour + d_supply + d_equip + d_weather + d_complex - 47.0 + noise
    delay_days = np.clip(np.round(raw_delay), 0, 260).astype(int)

    delay_map = pd.Series(delay_days, index=group_keys)
    df["delay_days"] = df["project_id"].map(delay_map).astype(int)
    duration_map = pd.Series(planned_duration, index=project_ids)
    threshold = np.maximum(5.0, 0.025 * df["project_id"].map(duration_map).astype(float))
    df["is_delayed"] = (df["delay_days"] > threshold).astype(int)
    df = df.drop(columns=["_row"])

    # ------------------------------------------------------- inject dirty values
    # Small, realistic data-quality defects. The training loader detects and fixes them.
    def inject(rate: float, col: str, transform) -> None:
        mask = rng.random(n_rows) < rate
        df.loc[mask, col] = transform(df.loc[mask, col])

    inject(0.0025, "material_availability_pct", lambda s: s + rng.uniform(100.5, 112.0, len(s)))
    inject(0.0020, "task_progress_pct", lambda s: s + rng.uniform(100.8, 107.0, len(s)))
    inject(0.0012, "equipment_utilization_pct", lambda s: s + rng.uniform(100.5, 110.0, len(s)))
    inject(0.0010, "humidity_pct", lambda s: np.minimum(s + rng.uniform(102.0, 116.0, len(s)), 125.0))
    inject(0.0015, "budget", lambda s: -np.abs(s))
    inject(0.0012, "planned_duration_days", lambda s: np.where(rng.random(len(s)) < 0.5, 0, -np.abs(s)))
    inject(0.0008, "elapsed_days", lambda s: -np.abs(s) - 1)

    # ------------------------------------------------------- inject missing cells
    for col, rate in MISSING_RATES.items():
        mask = rng.random(n_rows) < rate
        df.loc[mask, col] = np.nan
    for col in ("planned_workers", "planned_progress_pct", "material_delivery_delay_days"):
        mask = rng.random(n_rows) < 0.008
        df.loc[mask, col] = np.nan

    df = df.sort_values(["project_id", "elapsed_days"], kind="mergesort").reset_index(drop=True)
    return df[CSV_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the SitePulse AI Indian sample dataset.")
    parser.add_argument("--projects", type=int, default=2600, help="Number of projects to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--out",
        type=str,
        default=str(Path(__file__).resolve().parent / "sample_construction_delays.csv"),
        help="Output CSV path",
    )
    args = parser.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(args.projects, args.seed)
    df.to_csv(out_path, index=False, encoding="utf-8")
    n_projects = df["project_id"].nunique()
    delayed_pct = df.drop_duplicates("project_id")["is_delayed"].mean() * 100
    print(f"Wrote {len(df):,} rows across {n_projects:,} projects to {out_path}")
    print(f"Delayed projects: {delayed_pct:.1f}% | Mean delay: {df.drop_duplicates('project_id')['delay_days'].mean():.1f} days")


if __name__ == "__main__":
    main()
