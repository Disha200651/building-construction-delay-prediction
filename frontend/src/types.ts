export type RiskTier = "Low" | "Medium" | "High";

export interface Driver {
  feature: string;
  label: string;
  impact_days: number;
  impact_risk_pp: number;
  direction: "up" | "down";
  text: string;
}

export interface Prediction {
  delay_probability: number;
  delay_probability_pct: number;
  risk_tier: RiskTier;
  p10_days: number;
  p50_days: number;
  p90_days: number;
  point_model_days: number;
  /** Legacy alias of p50_days. */
  predicted_delay_days: number;
  start_date?: string | null;
  planned_completion_date?: string | null;
  /** Planned finish + p50_days. */
  forecast_completion_date?: string | null;
  /** Legacy alias of forecast_completion_date. */
  predicted_completion_date?: string | null;
  p10_completion_date?: string | null;
  p50_completion_date?: string | null;
  p90_completion_date?: string | null;
  drivers: Driver[];
  model_version: string;
}

export interface ProjectInput {
  project_name?: string | null;
  start_date?: string | null;
  phase: string;
  project_type: string;
  region: string;
  budget: number;
  actual_spend: number;
  planned_duration_days: number;
  elapsed_days: number;
  worker_count: number;
  planned_workers: number;
  material_availability_pct: number;
  material_delivery_delay_days: number;
  temperature_c: number;
  humidity_pct: number;
  rainfall_mm: number;
  equipment_utilization_pct: number;
  task_progress_pct: number;
  planned_progress_pct: number;
}

export interface Health {
  status: string;
  model_version: string;
  trained_at: string;
  best_models: {
    classification: { key: string; name: string };
    regression: { key: string; name: string };
  };
  artifacts_loaded: boolean;
  tasks: string[];
  database: { engine: string; file: string };
  dataset_source?: string;
  uptime_seconds: number;
  server_time: string;
}

export interface ImportanceRow {
  feature: string;
  label: string;
  importance: number;
  mean_signed: number;
  share_pct: number;
  direction: "+" | "-";
}

export interface ModelMetrics {
  display_name: string;
  family: string;
  metrics: Record<string, number>;
  confusion_matrix?: {
    true_negative: number;
    false_positive: number;
    false_negative: number;
    true_positive: number;
  };
  train_seconds?: number;
}

export interface QuantileReportEntry {
  quantile: number;
  pinball_loss: number;
  mae: number;
  train_seconds?: number;
}

export interface DataAudit {
  dataset_source: string;
  dataset_file: string;
  rows_input: number;
  rows_clean: number;
  rows_dropped_missing_target: number;
  projects_total: number;
  duplicates_removed: number;
  rules_applied: { rule: string; count: number; action: string }[];
  negative_budget_fixed: number;
  nonpositive_duration_fixed: number;
  negative_elapsed_fixed: number;
  percent_over_100_fixed: number;
  percent_below_0_fixed: number;
  missing_by_column: Record<string, number>;
  missing_cells_imputed_by_pipeline: number;
  missing_cells_input: number;
  target: {
    classification: string;
    regression: string;
    delayed_share_pct: number;
    delay_days_mean: number;
    delay_days_median: number;
    delay_days_zero_share_pct?: number;
    delay_days_zero_count?: number;
  };
  leakage: {
    dropped_columns: string[];
    reason: string;
    final_feature_columns: string[];
    verified_absent_from_X: string[];
  };
  split: {
    method: string;
    test_size: number;
    seed: number;
    train_rows: number;
    test_rows: number;
    train_projects: number;
    test_projects: number;
    group_overlap: number;
    delayed_test_rows?: number;
    on_time_test_rows?: number;
  };
  categorical_levels: Record<string, string[]>;
}

export interface Metrics {
  model_version: string;
  trained_at: string;
  risk_tiers: { low_max: number; high_min: number };
  thresholds: Record<string, number>;
  classification: {
    best: string;
    target: string;
    models: Record<string, ModelMetrics>;
  };
  regression: {
    best: string;
    target: string;
    models: Record<string, ModelMetrics>;
    quantile: {
      method: string;
      coverage_p10_p90: number;
      target_coverage: number;
      avg_interval_width_days: number;
      p50_metrics: { mae: number; pinball_loss: number };
      p10?: QuantileReportEntry;
      p50?: QuantileReportEntry;
      p90?: QuantileReportEntry;
    };
  };
  curves: {
    roc: { fpr: number; tpr: number }[];
    pr: { recall: number; precision: number }[];
    calibration: { mean_predicted: number; observed: number; count: number }[];
    regression_scatter: { actual: number; predicted: number }[];
    for_model: { classification: string; regression: string };
  };
  feature_importance: {
    risk: ImportanceRow[];
    days: ImportanceRow[];
    unit: Record<string, string>;
  };
  data_audit: DataAudit;
  dataset: { source: string; file: string; rows: number; projects: number };
  best_summary: {
    classification: {
      key: string;
      name: string;
      roc_auc: number;
      pr_auc: number;
      f1: number;
      precision: number;
      recall: number;
      brier: number;
    };
    regression: { key: string; name: string; mae: number; rmse: number; r2: number; mae_delayed_only?: number };
  };
}

export interface SCurve {
  planned: number[][];
  actual: number[][];
  forecast_p50: number[][];
  forecast_p90: number[][];
  markers: {
    planned_finish_day: number;
    p10_finish_day: number;
    p50_finish_day: number;
    p90_finish_day: number;
    actual_finish_day: number;
  };
}

export interface TimelineProject {
  project_id: string;
  project_name: string;
  phase?: string | null;
  project_type?: string | null;
  region?: string | null;
  start_date: string;
  report_date?: string | null;
  planned_duration_days: number;
  elapsed_days: number;
  planned_finish_date: string;
  actual_finish_date: string;
  p10_finish_date: string;
  p50_finish_date: string;
  p90_finish_date: string;
  delay_probability: number;
  delay_probability_pct: number;
  risk_tier: RiskTier;
  p10_days: number;
  p50_days: number;
  p90_days: number;
  predicted_delay_days: number;
  point_model_days?: number;
  status: "Completed" | "Active";
  variance_days?: number | null;
  true_delay_days: number;
  true_is_delayed: number;
  scurve: SCurve;
}

export interface OverviewData {
  kpis: {
    active_sites: number;
    high_risk_sites: number;
    medium_risk_sites?: number;
    low_risk_sites?: number;
    avg_predicted_delay_days: number;
    avg_delay_probability_pct?: number;
    tracked_sites: number;
  };
  best_model: {
    classification: Metrics["best_summary"]["classification"];
    regression: Metrics["best_summary"]["regression"];
    quantile_coverage_pct: number;
  };
  tier_counts: Record<RiskTier, number>;
  timeline: TimelineProject[];
  drivers: ImportanceRow[];
  model_version: string;
  generated_at: string;
}

export interface AdjustmentState {
  worker_change_pct: number;
  material_availability_delta_pp: number;
  material_delivery_delay_delta_days: number;
  equipment_utilization_delta_pp: number;
  rainfall_change_pct: number;
}

export interface SimulationDelta {
  risk_delta_pp: number;
  risk_delta_pct: number;
  delay_delta_days: number;
  p50_delta_days: number;
  p90_delta_days: number;
  tier_before: RiskTier;
  tier_after: RiskTier;
  improved: boolean;
}

export interface Simulation {
  baseline: Prediction;
  adjusted: Prediction;
  delta: SimulationDelta;
  adjustments: AdjustmentState;
  adjusted_inputs: Record<string, number | null>;
  scenario_id?: number;
  model_version: string;
}

export interface SavedProject {
  id: number;
  name: string;
  created_at: string | null;
  risk_tier: RiskTier;
  delay_probability: number;
  delay_probability_pct: number;
  predicted_delay_days: number;
  predicted_completion_date?: string | null;
  project: ProjectInput & Record<string, unknown>;
  prediction: Prediction;
}

export interface SavedProjectList {
  total: number;
  projects: SavedProject[];
}

export interface BatchRow {
  row_number: number;
  project_id: string;
  project_name: string;
  phase: string | null;
  project_type: string | null;
  region: string | null;
  delay_probability: number;
  delay_probability_pct: number;
  risk_tier: RiskTier;
  p10_days: number;
  p50_days: number;
  p90_days: number;
  point_model_days?: number;
  predicted_delay_days: number;
  planned_completion_date: string | null;
  forecast_completion_date?: string | null;
  predicted_completion_date: string | null;
  p50_completion_date: string | null;
  p90_completion_date: string | null;
  top_driver: string;
  top_drivers: Driver[];
}

export interface BatchWarning {
  level: "info" | "warning";
  message: string;
  count: number;
}

export interface BatchIssue {
  row: number;
  field: string;
  issue: string;
  action: string;
}

export interface BatchResult {
  run_id: string;
  filename: string;
  scored_at: string;
  summary: {
    rows_total: number;
    rows_scored: number;
    rows_skipped: number;
    risk_counts: Record<RiskTier, number>;
    high_risk_share_pct: number;
    avg_predicted_delay_days: number;
    avg_delay_probability_pct: number;
    warnings_count: number;
  };
  rows: BatchRow[];
  warnings: BatchWarning[];
  issues: BatchIssue[];
  columns: string[];
  export_url: string;
  save_url?: string;
  model_version: string;
}
