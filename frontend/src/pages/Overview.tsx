import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowUpRight,
  BarChart3,
  BookmarkPlus,
  Building2,
  CalendarRange,
  Clock,
  Gauge,
  TriangleAlert,
} from "lucide-react";
import { Bar, BarChart, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiGet } from "../api";
import type { OverviewData, SavedProjectList } from "../types";
import { CHART, fmtDate, fmtDateTime, fmtInt, fmtNum, tooltipStyle } from "../format";
import { Card, ErrorBanner, LoadingBlock, RiskPill } from "../components/ui";
import GanttChart from "../components/GanttChart";
import SCurveCard from "../components/SCurveCard";

type Tone = "green" | "terracotta" | "critical" | "neutral";

function KpiCard({
  icon,
  label,
  value,
  unit,
  sub,
  tone,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
  unit?: string;
  sub: string;
  tone: Tone;
}) {
  return (
    <article className={`kpi-card tone-${tone}`}>
      <div className="kpi-top">
        <span className="kpi-icon">{icon}</span>
        <span className="kpi-label">{label}</span>
      </div>
      <div className="kpi-value num">
        {value}
        {unit && <span className="kpi-unit">{unit}</span>}
      </div>
      <div className="kpi-sub">{sub}</div>
    </article>
  );
}

export default function Overview() {
  const [data, setData] = useState<OverviewData | null>(null);
  const [saved, setSaved] = useState<SavedProjectList | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(() => {
    setLoading(true);
    setError(null);
    Promise.all([apiGet<OverviewData>("/api/overview"), apiGet<SavedProjectList>("/api/projects?limit=6")])
      .then(([overview, savedList]) => {
        setData(overview);
        setSaved(savedList);
      })
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  useEffect(load, [load]);

  const driverData = useMemo(
    () =>
      (data?.drivers ?? []).slice(0, 8).map((d) => ({
        ...d,
        value: Math.round(d.importance * 100) / 100,
      })),
    [data],
  );

  const header = (
    <header className="page-head">
      <div>
        <span className="eyebrow">Overview</span>
        <h1>Portfolio Overview</h1>
      </div>
      <div className="head-chips">
        <a
          href="#tracked-sites"
          className="chip-plain chip-link"
          title="24 held-out timeline sites and saved SQLite scenarios. Click to jump to saved sites."
        >
          <CalendarRange size={14} />
          {data
            ? `${fmtInt(data.kpis.active_sites)} held-out · ${fmtInt(data.kpis.tracked_sites)} saved`
            : "Held-out portfolio"}
        </a>
        {data && <span className="chip-plain">Model v{data.model_version}</span>}
      </div>
    </header>
  );

  if (loading && !data) {
    return (
      <div className="page">
        {header}
        <div className="card">
          <LoadingBlock label="Scoring portfolio with the live model" />
        </div>
      </div>
    );
  }

  if (error && !data) {
    return (
      <div className="page">
        {header}
        <ErrorBanner message={`Could not load the dashboard: ${error}`} onRetry={load} />
      </div>
    );
  }

  if (!data) return null;

  const k = data.kpis;
  const highShare = k.active_sites ? Math.round((k.high_risk_sites / k.active_sites) * 100) : 0;
  const best = data.best_model;

  return (
    <div className="page">
      {header}

      <div className="kpi-grid">
        <KpiCard
          icon={<Building2 size={18} />}
          label="Active Sites"
          value={fmtInt(k.active_sites)}
          sub={`${fmtInt(k.active_sites)} held-out · ${fmtInt(k.tracked_sites)} saved`}
          tone="green"
        />
        <KpiCard
          icon={<TriangleAlert size={18} />}
          label="High-Risk Sites"
          value={fmtInt(k.high_risk_sites)}
          sub={`${highShare}% of portfolio · ${k.medium_risk_sites ?? 0} medium`}
          tone="critical"
        />
        <KpiCard
          icon={<Clock size={18} />}
          label="Avg. Predicted Delay"
          value={fmtNum(k.avg_predicted_delay_days, 1)}
          unit="days"
          sub="P50 forecast · portfolio mean"
          tone="terracotta"
        />
        <KpiCard
          icon={<Gauge size={18} />}
          label="Best Model MAE"
          value={fmtNum(best.regression.mae, 2)}
          unit="days"
          sub={`PR-AUC ${fmtNum(best.classification.pr_auc, 3)} · ${best.regression.name}`}
          tone="green"
        />
      </div>

      <Card
        title="Completion Timeline"
        icon={<CalendarRange size={17} />}
        subtitle="Planned vs. P10–P90 forecast vs. actual finish"
      >
        <GanttChart projects={data.timeline} />
      </Card>

      <div className="grid-2 grid-scurve">
        <SCurveCard projects={data.timeline} />

        <Card
          title="Top Delay Drivers"
          icon={<BarChart3 size={17} />}
          subtitle="Mean |SHAP| on held-out rows"
          action={<span className="unit-chip">days</span>}
        >
          <div className="chart-box" style={{ height: Math.max(260, driverData.length * 36 + 16) }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={driverData}
                layout="vertical"
                margin={{ top: 2, right: 54, bottom: 2, left: 4 }}
                barCategoryGap={10}
              >
                <XAxis type="number" hide domain={[0, (max: number) => max * 1.24]} />
                <YAxis
                  type="category"
                  dataKey="label"
                  width={142}
                  tickLine={false}
                  axisLine={false}
                  tick={{ fontSize: 12, fill: CHART.ink }}
                />
                <Tooltip
                  {...tooltipStyle()}
                  cursor={{ fill: "rgba(27, 94, 74, 0.05)" }}
                  formatter={(value: any, _name: any, item: any) => [
                    `${fmtNum(Number(value), 2)} days · ${fmtNum(item?.payload?.share_pct ?? 0, 1)}% share`,
                    "Mean |SHAP|",
                  ]}
                />
                <Bar dataKey="value" barSize={15} radius={[0, 5, 5, 0]} isAnimationActive={false}>
                  {driverData.map((d) => (
                    <Cell key={d.feature} fill={d.direction === "+" ? CHART.terracotta : CHART.green} />
                  ))}
                  <LabelList
                    dataKey="value"
                    position="right"
                    fill={CHART.muted}
                    fontSize={11}
                    formatter={(value: any) => `${fmtNum(Number(value), 1)}d`}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="legend-row">
            <span><i className="dot dot-up" /> Raises delay</span>
            <span><i className="dot dot-down" /> Reduces delay</span>
          </div>
        </Card>
      </div>

      <div id="tracked-sites" className="anchor-section">
      <Card
        title="Tracked Sites"
        icon={<BookmarkPlus size={17} />}
        subtitle="Saved predictions from Predict & Simulate"
        action={
          <Link to="/predict" className="btn btn-secondary btn-sm">
            New prediction <ArrowUpRight size={14} />
          </Link>
        }
      >
        {saved && saved.projects.length > 0 ? (
          <div className="table-scroll">
            <table className="table">
              <thead>
                <tr>
                  <th>Site</th>
                  <th>Type</th>
                  <th className="num">Risk</th>
                  <th className="num">Expected delay</th>
                  <th>Forecast finish</th>
                  <th className="num">Saved</th>
                </tr>
              </thead>
              <tbody>
                {saved.projects.map((p) => (
                  <tr key={p.id}>
                    <td>
                      <span className="cell-strong">{p.name}</span>
                    </td>
                    <td className="muted">
                      {[p.project?.project_type, p.project?.region].filter(Boolean).join(" · ") || "—"}
                    </td>
                    <td className="num">
                      <RiskPill tier={p.risk_tier} pct={p.delay_probability_pct} size="sm" />
                    </td>
                    <td className="num">{fmtNum(p.predicted_delay_days, 1)} d</td>
                    <td>{fmtDate(p.predicted_completion_date)}</td>
                    <td className="num muted">{fmtDateTime(p.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-inline">
            <BookmarkPlus size={18} />
            <span>No tracked sites yet. Save a prediction to follow it here.</span>
            <Link to="/predict" className="btn btn-primary btn-sm">
              Open Predict &amp; Simulate
            </Link>
          </div>
        )}
      </Card>
      </div>
    </div>
  );
}
