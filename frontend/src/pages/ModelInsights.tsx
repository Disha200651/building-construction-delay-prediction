import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Database,
  Gauge,
  GitCompare,
  ShieldCheck,
  Star,
  Target,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  LabelList,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiGet } from "../api";
import type { Metrics } from "../types";
import { AXIS_TICK, CHART, fmtDateTime, fmtInt, fmtNum, tooltipStyle } from "../format";
import { Card, ErrorBanner, LoadingBlock } from "../components/ui";

const MODEL_ORDER = ["baseline", "random_forest", "gradient_boosting"];

function BestTag() {
  return (
    <span className="best-tag">
      <Star size={11} /> Best
    </span>
  );
}

function AuditBadge({ text, tone }: { text: string; tone: "ok" | "fix" }) {
  return (
    <li className={`audit-badge ${tone === "fix" ? "is-fix" : "is-ok"}`}>
      {tone === "fix" ? <AlertTriangle size={13} /> : <CheckCircle2 size={13} />}
      <span>{text}</span>
    </li>
  );
}

export default function ModelInsights() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [impMode, setImpMode] = useState<"days" | "risk">("days");

  const load = useCallback(() => {
    setLoading(true);
    setError(null);
    apiGet<Metrics>("/api/metrics")
      .then(setMetrics)
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  useEffect(load, [load]);

  const impRows = useMemo(() => {
    if (!metrics) return [];
    return metrics.feature_importance[impMode].slice(0, 10).map((d) => ({ ...d, value: Math.round(d.importance * 100) / 100 }));
  }, [metrics, impMode]);

  const scatterMax = useMemo(() => {
    if (!metrics) return 100;
    const maxVal = Math.max(...metrics.curves.regression_scatter.flatMap((p) => [p.actual, p.predicted]), 10);
    return Math.ceil(maxVal / 10) * 10;
  }, [metrics]);
  const scatterTicks = useMemo(() => {
    const set = new Set<number>();
    for (const f of [0, 0.25, 0.5, 0.75, 1]) set.add(Math.round(scatterMax * f));
    return Array.from(set);
  }, [scatterMax]);

  const header = (
    <header className="page-head">
      <div>
        <span className="eyebrow">Model Insights</span>
        <h1>Model Comparison &amp; Audit</h1>
      </div>
      {metrics && (
        <div className="head-chips">
          <span className="chip-plain">Artifacts v{metrics.model_version}</span>
          <span className="chip-plain">Trained {fmtDateTime(metrics.trained_at)}</span>
        </div>
      )}
    </header>
  );

  if (loading && !metrics) {
    return (
      <div className="page">
        {header}
        <div className="card">
          <LoadingBlock label="Loading evaluation metrics" />
        </div>
      </div>
    );
  }
  if (error && !metrics) {
    return (
      <div className="page">
        {header}
        <ErrorBanner message={`Could not load metrics: ${error}`} onRetry={load} />
      </div>
    );
  }
  if (!metrics) return null;

  const clsBest = metrics.classification.best;
  const regBest = metrics.regression.best;
  const clsModels = MODEL_ORDER.map((key) => ({ key, ...metrics.classification.models[key] })).filter((m) => m.display_name);
  const regModels = MODEL_ORDER.map((key) => ({ key, ...metrics.regression.models[key] })).filter((m) => m.display_name);
  const bestCls = metrics.classification.models[clsBest];
  const bestReg = metrics.regression.models[regBest];
  const bestSummary = metrics.best_summary;
  const cm = bestCls.confusion_matrix;
  const q = metrics.regression.quantile;
  const a = metrics.data_audit;
  const tooltip = tooltipStyle();
  const coveragePct = Math.round(q.coverage_p10_p90 * 1000) / 10;
  const targetPct = Math.round(q.target_coverage * 100);

  const auditGroups: { title: string; icon: React.ReactNode; items: { text: string; tone: "ok" | "fix" }[] }[] = [
    {
      title: "Split integrity",
      icon: <GitCompare size={15} />,
      items: [
        { text: `Method: ${a.split.method}`, tone: "ok" },
        { text: `Shared projects across splits: ${a.split.group_overlap}`, tone: "ok" },
        { text: `Train: ${fmtInt(a.split.train_rows)} rows · ${fmtInt(a.split.train_projects)} projects`, tone: "ok" },
        { text: `Test: ${fmtInt(a.split.test_rows)} rows · ${fmtInt(a.split.test_projects)} projects`, tone: "ok" },
      ],
    },
    {
      title: "Missing values",
      icon: <Activity size={15} />,
      items: [
        { text: "Median / mode imputation inside ColumnTransformer · fit on train only", tone: "ok" },
        { text: `${fmtInt(a.missing_cells_imputed_by_pipeline)} missing cells imputed by the pipeline`, tone: "ok" },
        { text: "Missingness indicator flags added to the numeric block", tone: "ok" },
        { text: `${fmtInt(a.missing_cells_input)} empty input cells in the raw dataset`, tone: "ok" },
      ],
    },
    {
      title: "Out-of-range warnings",
      icon: <AlertTriangle size={15} />,
      items:
        a.rules_applied.length > 0
          ? a.rules_applied.map((r) => ({
              text: `${r.rule.replace(/_/g, " ")} ×${r.count} → ${r.action}`,
              tone: "fix" as const,
            }))
          : [{ text: "No negative or over-100% values found", tone: "ok" as const }],
    },
    {
      title: "Leakage guard",
      icon: <ShieldCheck size={15} />,
      items: [
        { text: `Targets dropped from X: ${a.leakage.dropped_columns.filter((c) => ["is_delayed", "delay_days"].includes(c)).join(", ")}`, tone: "ok" },
        { text: `Identifiers & dates excluded: ${a.leakage.dropped_columns.filter((c) => !["is_delayed", "delay_days"].includes(c)).join(", ")}`, tone: "ok" },
        { text: `Verified absent from X: ${a.leakage.verified_absent_from_X.length} columns`, tone: "ok" },
        { text: `${a.leakage.final_feature_columns.length} model inputs · OneHotEncoder(handle_unknown="ignore")`, tone: "ok" },
      ],
    },
  ];

  return (
    <div className="page">
      {header}

      <div className="grid-2 grid-tables">
        <Card
          title="Classification"
          icon={<GitCompare size={17} />}
          subtitle="Target: is_delayed · held-out projects"
          action={<span className="unit-chip">{fmtInt(a.split.test_rows)} rows</span>}
        >
          <div className="table-scroll">
            <table className="table table-compact">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">ROC-AUC</th>
                  <th className="num">PR-AUC</th>
                  <th className="num">F1</th>
                  <th className="num">Precision</th>
                  <th className="num">Recall</th>
                  <th className="num">Brier ↓</th>
                </tr>
              </thead>
              <tbody>
                {clsModels.map((m) => (
                  <tr key={m.key} className={m.key === clsBest ? "is-best" : ""}>
                    <td>
                      <div className="model-cell">
                        <span className="model-name">
                          {m.display_name}
                          {m.key === clsBest && <BestTag />}
                        </span>
                        <span className="model-family">{m.family}</span>
                      </div>
                    </td>
                    <td className="num">{fmtNum(m.metrics.roc_auc, 3)}</td>
                    <td className="num">{fmtNum(m.metrics.pr_auc, 3)}</td>
                    <td className="num">{fmtNum(m.metrics.f1, 3)}</td>
                    <td className="num">{fmtNum(m.metrics.precision, 3)}</td>
                    <td className="num">{fmtNum(m.metrics.recall, 3)}</td>
                    <td className="num">{fmtNum(m.metrics.brier, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card
          title="Regression"
          icon={<Target size={17} />}
          subtitle="Target: delay_days · held-out projects"
          action={<span className="unit-chip">{fmtInt(a.split.test_rows)} rows</span>}
        >
          <div className="table-scroll">
            <table className="table table-compact">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">MAE (days) ↓</th>
                  <th className="num">RMSE (days) ↓</th>
                  <th className="num">R² ↑</th>
                </tr>
              </thead>
              <tbody>
                {regModels.map((m) => (
                  <tr key={m.key} className={m.key === regBest ? "is-best" : ""}>
                    <td>
                      <div className="model-cell">
                        <span className="model-name">
                          {m.display_name}
                          {m.key === regBest && <BestTag />}
                        </span>
                        <span className="model-family">{m.family}</span>
                      </div>
                    </td>
                    <td className="num">{fmtNum(m.metrics.mae, 2)}</td>
                    <td className="num">{fmtNum(m.metrics.rmse, 2)}</td>
                    <td className="num">{fmtNum(m.metrics.r2, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="card-note">
            Best regressor: <strong>{bestSummary.regression.name}</strong> · MAE {fmtNum(bestSummary.regression.mae, 2)} days · RMSE{" "}
            {fmtNum(bestSummary.regression.rmse, 2)} days
          </p>
        </Card>
      </div>

      <div className="grid-2">
        <Card
          title="Calibration Curve"
          icon={<Activity size={17} />}
          subtitle={`${bestCls.display_name} · predicted risk vs. observed delay rate`}
          action={<span className="unit-chip">Brier {fmtNum(bestSummary.classification.brier, 3)}</span>}
        >
          <div className="chart-box chart-box-md">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={metrics.curves.calibration} margin={{ top: 8, right: 24, bottom: 24, left: 0 }}>
                <CartesianGrid stroke={CHART.grid} />
                <XAxis
                  type="number"
                  dataKey="mean_predicted"
                  domain={[0, 1]}
                  ticks={[0, 0.25, 0.5, 0.75, 1]}
                  tick={AXIS_TICK}
                  tickLine={false}
                  tickMargin={5}
                  axisLine={{ stroke: CHART.line }}
                  tickFormatter={(v) => fmtNum(Number(v), 2)}
                  label={{ value: "Mean predicted risk", position: "insideBottom", offset: -13, fill: CHART.muted, fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  width={44}
                  domain={[0, 1]}
                  ticks={[0, 0.25, 0.5, 0.75, 1]}
                  tick={AXIS_TICK}
                  tickLine={false}
                  axisLine={false}
                  tickMargin={4}
                  tickFormatter={(v) => fmtNum(Number(v), 2)}
                />
                <Tooltip
                  {...tooltip}
                  formatter={(value: any, _name: any, item: any) => [
                    `${fmtNum(Number(value), 2)} · n=${item?.payload?.count ?? "—"}`,
                    "Observed delayed",
                  ]}
                  labelFormatter={(label: any) => `Mean predicted risk ${fmtNum(Number(label), 2)}`}
                />
                <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke={CHART.neutralLight} strokeDasharray="5 4" />
                <Line
                  type="monotone"
                  dataKey="observed"
                  stroke={CHART.terracotta}
                  strokeWidth={2.4}
                  dot={{ r: 3.5, fill: CHART.terracotta, strokeWidth: 0 }}
                  activeDot={{ r: 5, fill: CHART.terracotta, stroke: "#FFFFFF", strokeWidth: 2 }}
                  isAnimationActive={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <div className="legend-row">
            <span><i className="lg lg-actual-line" /> Observed delay rate</span>
            <span><i className="lg lg-dash-neutral" /> Perfect calibration</span>
          </div>
        </Card>

        <Card
          title="Actual vs. Predicted Delay"
          icon={<Target size={17} />}
          subtitle={`${bestReg.display_name} · delay days on held-out rows`}
          action={<span className="unit-chip">R² {fmtNum(bestSummary.regression.r2, 3)}</span>}
        >
          <div className="chart-box chart-box-md">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 8, right: 24, bottom: 26, left: 0 }}>
                <CartesianGrid stroke={CHART.grid} />
                <XAxis
                  type="number"
                  dataKey="actual"
                  name="Actual"
                  domain={[0, scatterMax]}
                  ticks={scatterTicks}
                  tick={AXIS_TICK}
                  tickLine={false}
                  tickMargin={5}
                  axisLine={{ stroke: CHART.line }}
                  label={{ value: "Actual delay (days)", position: "insideBottom", offset: -13, fill: CHART.muted, fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  dataKey="predicted"
                  name="Predicted"
                  width={58}
                  domain={[0, scatterMax]}
                  ticks={scatterTicks}
                  tick={AXIS_TICK}
                  tickLine={false}
                  axisLine={false}
                  tickMargin={4}
                  label={{ value: "Predicted (days)", angle: -90, position: "insideLeft", offset: 12, fill: CHART.muted, fontSize: 11 }}
                />
                <Tooltip
                  {...tooltip}
                  cursor={{ strokeDasharray: "3 3", stroke: CHART.neutralLight }}
                  formatter={(value: any, name: any) => [
                    `${fmtNum(Number(value), 1)} days`,
                    name === "actual" ? "Actual delay" : "Predicted delay",
                  ]}
                />
                <ReferenceLine
                  segment={[{ x: 0, y: 0 }, { x: scatterMax, y: scatterMax }]}
                  stroke={CHART.neutral}
                  strokeDasharray="5 4"
                />
                <Scatter data={metrics.curves.regression_scatter} fill={CHART.green} fillOpacity={0.5} isAnimationActive={false} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="legend-row">
            <span><i className="dot dot-down" /> Held-out rows</span>
            <span><i className="lg lg-dash-neutral" /> Perfect prediction</span>
            <span className="legend-right">All-row MAE {fmtNum(bestSummary.regression.mae, 2)} d</span>
          </div>
          <p className="hygiene-note">
            <strong>Target hygiene note.</strong> {fmtNum(a.target.delayed_share_pct, 1)}% of rows are delayed.{" "}
            {fmtNum(a.target.delay_days_zero_share_pct ?? 0, 1)}% of <code>delay_days</code> values are censored at 0 d (on-time projects are floored at zero), so the zero line is dense. All-row MAE is{" "}
            <strong>{fmtNum(bestSummary.regression.mae, 2)} d</strong>; MAE on delayed-only rows is{" "}
            <strong>{fmtNum(bestReg.metrics.mae_delayed_only, 2)} d</strong> across {fmtInt(a.split.delayed_test_rows ?? 0)} delayed held-out rows.
          </p>
        </Card>
      </div>

      <div className="grid-2 grid-importance">
        <Card
          title="Feature Importance"
          icon={<BarChart3 size={17} />}
          subtitle="Global mean |SHAP| across held-out rows"
          action={
            <div className="chip-row">
              <button type="button" className={`chip ${impMode === "days" ? "is-active" : ""}`} onClick={() => setImpMode("days")}>
                Delay · days
              </button>
              <button type="button" className={`chip ${impMode === "risk" ? "is-active" : ""}`} onClick={() => setImpMode("risk")}>
                Risk · % pts
              </button>
            </div>
          }
        >
          <div className="chart-box" style={{ height: Math.max(280, impRows.length * 30 + 16) }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={impRows} layout="vertical" margin={{ top: 2, right: 58, bottom: 2, left: 4 }} barCategoryGap={8}>
                <XAxis type="number" hide domain={[0, (max: number) => max * 1.25]} />
                <YAxis
                  type="category"
                  dataKey="label"
                  width={142}
                  tickLine={false}
                  axisLine={false}
                  tick={{ fontSize: 12, fill: CHART.ink }}
                />
                <Tooltip
                  {...tooltip}
                  cursor={{ fill: "rgba(27, 94, 74, 0.05)" }}
                  formatter={(value: any, _name: any, item: any) => [
                    `${fmtNum(Number(value), 2)} ${impMode === "risk" ? "% points" : "days"} · ${fmtNum(item?.payload?.share_pct ?? 0, 1)}% share`,
                    "Mean |SHAP|",
                  ]}
                />
                <Bar dataKey="value" barSize={14} radius={[0, 5, 5, 0]} isAnimationActive={false}>
                  {impRows.map((d) => (
                    <Cell key={d.feature} fill={d.direction === "+" ? CHART.terracotta : CHART.green} />
                  ))}
                  <LabelList
                    dataKey="value"
                    position="right"
                    fill={CHART.muted}
                    fontSize={11}
                    formatter={(value: any) => `${fmtNum(Number(value), 1)}${impMode === "risk" ? "%" : "d"}`}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="legend-row">
            <span><i className="dot dot-up" /> Higher value raises delay</span>
            <span><i className="dot dot-down" /> Higher value reduces delay</span>
          </div>
        </Card>

        <div className="stack-col">
          <Card
            title="Quantile Uncertainty"
            icon={<Gauge size={17} />}
            subtitle="Gradient boosting quantile loss · P10 / P50 / P90"
          >
            <div className="coverage-wrap">
              <div className="coverage-top">
                <span className="detail-label">P10–P90 interval coverage</span>
                <span className="coverage-value num">{fmtNum(coveragePct, 1)}%</span>
              </div>
              <div className="coverage-track">
                <span className="coverage-fill" style={{ width: `${Math.min(100, coveragePct)}%` }} />
                <span className="coverage-target" style={{ left: `${targetPct}%` }}>
                  <em>target {targetPct}%</em>
                </span>
              </div>
            </div>
            <div className="stat-grid">
              <div className="stat-tile">
                <span className="detail-label">Avg. interval width</span>
                <span className="stat-value num">{fmtNum(q.avg_interval_width_days, 1)} d</span>
              </div>
              <div className="stat-tile">
                <span className="detail-label">P50 MAE</span>
                <span className="stat-value num">{fmtNum(q.p50_metrics.mae, 2)} d</span>
              </div>
              <div className="stat-tile">
                <span className="detail-label">P10 pinball loss</span>
                <span className="stat-value num">{fmtNum(q.p10?.pinball_loss, 2)}</span>
              </div>
              <div className="stat-tile">
                <span className="detail-label">P90 pinball loss</span>
                <span className="stat-value num">{fmtNum(q.p90?.pinball_loss, 2)}</span>
              </div>
            </div>
            <p className="card-note">Intervals are sorted P10 ≤ P50 ≤ P90 at inference and clipped at 0 days.</p>
          </Card>

          {cm && (
            <Card
              title="Confusion Matrix"
              icon={<GitCompare size={17} />}
              subtitle={`${bestCls.display_name} · threshold ${fmtNum(metrics.thresholds.classification ?? 0.5, 2)}`}
            >
              <div className="confusion-grid">
                <div className="cm-tile is-correct">
                  <span className="cm-label">True negative</span>
                  <span className="cm-value num">{fmtInt(cm.true_negative)}</span>
                  <span className="cm-sub">on time · cleared</span>
                </div>
                <div className="cm-tile is-false">
                  <span className="cm-label">False positive</span>
                  <span className="cm-value num">{fmtInt(cm.false_positive)}</span>
                  <span className="cm-sub">on time · flagged</span>
                </div>
                <div className="cm-tile is-false">
                  <span className="cm-label">False negative</span>
                  <span className="cm-value num">{fmtInt(cm.false_negative)}</span>
                  <span className="cm-sub">delayed · missed</span>
                </div>
                <div className="cm-tile is-correct">
                  <span className="cm-label">True positive</span>
                  <span className="cm-value num">{fmtInt(cm.true_positive)}</span>
                  <span className="cm-sub">delayed · caught</span>
                </div>
              </div>
            </Card>
          )}
        </div>
      </div>

      <div className="grid-2 grid-roc">
        <Card
          title="ROC Curve"
          icon={<Activity size={17} />}
          subtitle={`${bestCls.display_name} · true positive vs. false positive rate`}
          action={<span className="unit-chip">ROC-AUC {fmtNum(bestSummary.classification.roc_auc, 3)}</span>}
        >
          <div className="chart-box chart-box-sm">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={metrics.curves.roc} margin={{ top: 8, right: 22, bottom: 24, left: 0 }}>
                <CartesianGrid stroke={CHART.grid} />
                <XAxis
                  type="number"
                  dataKey="fpr"
                  domain={[0, 1]}
                  ticks={[0, 0.5, 1]}
                  tick={AXIS_TICK}
                  tickLine={false}
                  tickMargin={5}
                  axisLine={{ stroke: CHART.line }}
                  tickFormatter={(v) => fmtNum(Number(v), 1)}
                  label={{ value: "False positive rate", position: "insideBottom", offset: -13, fill: CHART.muted, fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  width={38}
                  dataKey="tpr"
                  domain={[0, 1]}
                  ticks={[0, 0.5, 1]}
                  tick={AXIS_TICK}
                  tickLine={false}
                  axisLine={false}
                  tickMargin={4}
                  tickFormatter={(v) => fmtNum(Number(v), 1)}
                />
                <Tooltip
                  {...tooltip}
                  formatter={(value: any, _name: any, item: any) => [
                    `TPR ${fmtNum(Number(value), 2)} · FPR ${fmtNum(Number(item?.payload?.fpr ?? 0), 2)}`,
                    "ROC",
                  ]}
                />
                <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke={CHART.neutralLight} strokeDasharray="5 4" />
                <Line type="monotone" dataKey="tpr" stroke={CHART.green} strokeWidth={2.4} dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card
          title="Precision–Recall Curve"
          icon={<Activity size={17} />}
          subtitle={`${bestCls.display_name} · precision vs. recall`}
          action={<span className="unit-chip">PR-AUC {fmtNum(bestSummary.classification.pr_auc, 3)}</span>}
        >
          <div className="chart-box chart-box-sm">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={metrics.curves.pr} margin={{ top: 8, right: 22, bottom: 24, left: 0 }}>
                <CartesianGrid stroke={CHART.grid} />
                <XAxis
                  type="number"
                  dataKey="recall"
                  domain={[0, 1]}
                  ticks={[0, 0.5, 1]}
                  tick={AXIS_TICK}
                  tickLine={false}
                  tickMargin={5}
                  axisLine={{ stroke: CHART.line }}
                  tickFormatter={(v) => fmtNum(Number(v), 1)}
                  label={{ value: "Recall", position: "insideBottom", offset: -13, fill: CHART.muted, fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  width={38}
                  dataKey="precision"
                  domain={[0, 1]}
                  ticks={[0, 0.5, 1]}
                  tick={AXIS_TICK}
                  tickLine={false}
                  axisLine={false}
                  tickMargin={4}
                  tickFormatter={(v) => fmtNum(Number(v), 1)}
                />
                <Tooltip
                  {...tooltip}
                  formatter={(value: any, _name: any, item: any) => [
                    `Precision ${fmtNum(Number(value), 2)} · Recall ${fmtNum(Number(item?.payload?.recall ?? 0), 2)}`,
                    "PR",
                  ]}
                />
                <Line
                  type="monotone"
                  dataKey="precision"
                  stroke={CHART.terracotta}
                  strokeWidth={2.4}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <Card
        title="Data & Leakage Audit"
        icon={<Database size={17} />}
        subtitle={`${metrics.dataset.source} · ${a.dataset_file} · ${fmtInt(a.rows_clean)} clean rows · ${fmtInt(a.projects_total)} projects · delayed share ${fmtNum(a.target.delayed_share_pct, 1)}%`}
      >
        <div className="audit-grid">
          {auditGroups.map((g) => (
            <div className="audit-group" key={g.title}>
              <div className="audit-group-head">
                <span className="audit-group-icon">{g.icon}</span>
                <span>{g.title}</span>
              </div>
              <ul className="audit-list">
                {g.items.map((it, i) => (
                  <AuditBadge key={i} text={it.text} tone={it.tone} />
                ))}
              </ul>
            </div>
          ))}
        </div>
        <p className="card-note">
          Target rule: delayed when delay exceeds max(5 days, 2.5% of planned duration). Mean delay {fmtNum(a.target.delay_days_mean, 1)} days ·
          median {fmtNum(a.target.delay_days_median, 1)} days.
        </p>
      </Card>
    </div>
  );
}
