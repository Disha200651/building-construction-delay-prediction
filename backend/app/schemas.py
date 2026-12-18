"""Pydantic v2 request / response schemas for the SitePulse AI API."""
from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ProjectInput(BaseModel):
    """One project progress report. Constraints catch impossible inputs before scoring."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    project_name: str | None = Field(default=None, max_length=120)
    start_date: date | None = None
    phase: str = Field(..., min_length=2, max_length=40)
    project_type: str = Field(..., min_length=2, max_length=40)
    region: str = Field(..., min_length=2, max_length=40)

    budget: float = Field(..., ge=0, le=1e13, description="Total project budget (INR)")
    actual_spend: float = Field(..., ge=0, le=1e13, description="Spend to date (INR)")
    planned_duration_days: float = Field(..., gt=0, le=5000)
    elapsed_days: float = Field(..., ge=0, le=10000)
    worker_count: float = Field(..., ge=0, le=100000)
    planned_workers: float = Field(..., gt=0, le=100000)
    material_availability_pct: float = Field(..., ge=0, le=100)
    material_delivery_delay_days: float = Field(..., ge=0, le=365)
    temperature_c: float = Field(..., ge=-60, le=60)
    humidity_pct: float = Field(..., ge=0, le=100)
    rainfall_mm: float = Field(..., ge=0, le=2000)
    equipment_utilization_pct: float = Field(..., ge=0, le=100)
    task_progress_pct: float = Field(..., ge=0, le=100)
    planned_progress_pct: float = Field(..., ge=0, le=100)

    @field_validator("phase", "project_type", "region")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v.strip()


class Driver(BaseModel):
    feature: str
    label: str
    impact_days: float
    impact_risk_pp: float
    direction: Literal["up", "down"]
    text: str


class PredictionResponse(BaseModel):
    delay_probability: float = Field(..., ge=0, le=1)
    delay_probability_pct: float = Field(..., ge=0, le=100)
    risk_tier: Literal["Low", "Medium", "High"]
    p10_days: float
    p50_days: float = Field(..., description="Primary expected delay in days")
    p90_days: float
    point_model_days: float = Field(..., description="Secondary diagnostic: regressor point estimate in days")
    predicted_delay_days: float = Field(..., description="Legacy alias of p50_days")
    start_date: str | None = None
    planned_completion_date: str | None = None
    forecast_completion_date: str | None = Field(default=None, description="Planned finish + p50_days")
    predicted_completion_date: str | None = Field(default=None, description="Legacy alias of forecast_completion_date")
    p10_completion_date: str | None = None
    p50_completion_date: str | None = None
    p90_completion_date: str | None = None
    drivers: list[Driver]
    model_version: str


class SimulationAdjustments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker_change_pct: float = Field(default=0.0, ge=-80, le=200, description="Change in on-site workers (%)")
    material_availability_delta_pp: float = Field(default=0.0, ge=-60, le=60, description="Change in material availability (percentage points)")
    material_delivery_delay_delta_days: float = Field(default=0.0, ge=-30, le=30, description="Change in delivery delay (days)")
    equipment_utilization_delta_pp: float = Field(default=0.0, ge=-60, le=60, description="Change in equipment utilization (percentage points)")
    rainfall_change_pct: float = Field(default=0.0, ge=-100, le=100, description="Change in rainfall (%)")


class SimulationRequest(BaseModel):
    project: ProjectInput
    adjustments: SimulationAdjustments = Field(default_factory=SimulationAdjustments)
    scenario_name: str | None = Field(default=None, max_length=160)
    save_scenario: bool = False
    saved_project_id: int | None = None


class SimulationDelta(BaseModel):
    risk_delta_pp: float
    risk_delta_pct: float
    delay_delta_days: float
    p50_delta_days: float
    p90_delta_days: float
    tier_before: Literal["Low", "Medium", "High"]
    tier_after: Literal["Low", "Medium", "High"]
    improved: bool


class SimulationResponse(BaseModel):
    baseline: PredictionResponse
    adjusted: PredictionResponse
    delta: SimulationDelta
    adjustments: dict[str, float]
    adjusted_inputs: dict[str, Any]
    scenario_id: int | None = None
    model_version: str


class SaveProjectRequest(BaseModel):
    name: str | None = Field(default=None, max_length=160)
    project: ProjectInput


class SavedProjectResponse(BaseModel):
    id: int
    name: str
    created_at: str | None
    risk_tier: Literal["Low", "Medium", "High"]
    delay_probability: float
    delay_probability_pct: float
    predicted_delay_days: float
    predicted_completion_date: str | None = None
    project: dict[str, Any]
    prediction: PredictionResponse


class SavedProjectList(BaseModel):
    total: int
    projects: list[SavedProjectResponse]


class ScenarioResponse(BaseModel):
    id: int
    name: str
    created_at: str | None
    saved_project_id: int | None = None
    baseline_probability: float
    adjusted_probability: float
    delay_delta_days: float
    risk_delta_pct: float
