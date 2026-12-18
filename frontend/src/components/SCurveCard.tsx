import { useMemo, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { LineChart as LineChartIcon } from "lucide-react";
import type { TimelineProject } from "../types";
import { AXIS_TICK, CHART, fmtDate, fmtNum, tooltipStyle } from "../format";
import { Card, RiskPill } from "./ui";

function interpolate(points: number[][], x: number): number | null {
  if (!points.length) return null;
  if (x < points[0][0] || x > points[points.length - 1][0]) return null;
  for (let i = 1; i < points.length; i++) {
    const [x0, y0] = points[i - 1];
    const [x1, y1] = points[i];
    if (x <= x1) {
      if (x1 === x0) return y1;
      return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0);
    }
  }
  return null;
}

const round1 = (v: number | null) => (v === null ? null : Math.round(v * 10) / 10);

export default function SCurveCard({ projects }: { projects: TimelineProject[] }) {
  const [selectedId, setSelectedId] = useState<string>(projects[0]?.project_id ?? "");
  const project = projects.find((p) => p.project_id === selectedId) ?? projects[0];

  const chart = useMemo(() => {
    if (!project) return null;
    const sc = project.scurve;
    const maxDay = Math.max(
      sc.markers.p90_finish_day,
      sc.markers.actual_finish_day,
      sc.markers.planned_finish_day,
      (sc.actual[sc.actual.length - 1] ?? [0])[0],
    );
    const n = 40;
    const data = Array.from({ length: n + 1 }, (_, i) => {
      const day = (maxDay * i) / n;
      return {
        day: Math.round(day),
        planned: round1(interpolate(sc.planned, day)),
        actual: round1(interpolate(sc.actual, day)),
        p50: round1(interpolate(sc.forecast_p50, day)),
        p90: round1(interpolate(sc.forecast_p90, day)),
      };
    });
    return { data, maxDay: Math.ceil(maxDay / 10) * 10, markers: sc.markers };
  }, [project]);

  if (!project || !chart) {
    return (
      <Card title="Progress S-Curve" icon={<LineChartIcon size={17} />}>
        <p className="muted-note">No project history available.</p>
      </Card>
    );
  }

  const { markers } = chart;
  const tooltip = tooltipStyle();

  return (
    <Card
      title="Progress S-Curve"
      icon={<LineChartIcon size={17} />}
      subtitle="Cumulative progress · days from start"
      action={
        <select
          className="input select select-sm"
          value={project.project_id}
          onChange={(e) => setSelectedId(e.target.value)}
          aria-label="Select project for S-curve"
        >
          {projects.map((p) => (
            <option key={p.project_id} value={p.project_id}>
              {p.project_name}
            </option>
          ))}
        </select>
      }
    >
      <div className="scurve-topline">
        <RiskPill tier={project.risk_tier} pct={project.delay_probability_pct} size="sm" />
        <span className="scurve-meta">
          Plan {fmtNum(project.planned_duration_days, 0)} d · P50 {fmtDate(project.p50_finish_date)} · P90{" "}
          {fmtDate(project.p90_finish_date)}
        </span>
      </div>
      <div className="chart-box chart-box-sm">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={chart.data} margin={{ top: 8, right: 12, bottom: 4, left: -14 }}>
            <CartesianGrid stroke={CHART.grid} vertical={false} />
            <XAxis
              dataKey="day"
              type="number"
              domain={[0, chart.maxDay]}
              tick={AXIS_TICK}
              tickLine={false}
              axisLine={{ stroke: CHART.line }}
              tickFormatter={(v) => `${v}d`}
            />
            <YAxis
              domain={[0, 100]}
              ticks={[0, 25, 50, 75, 100]}
              tick={AXIS_TICK}
              tickLine={false}
              axisLine={false}
              tickFormatter={(v) => `${v}%`}
            />
            <Tooltip
              {...tooltip}
              labelFormatter={(label) => `Day ${label} from start`}
              formatter={(value: any, name: any) => {
                const names: Record<string, string> = {
                  planned: "Planned",
                  actual: "Actual",
                  p50: "Forecast P50",
                  p90: "Forecast P90",
                };
                return [value === null || value === undefined ? "—" : `${fmtNum(Number(value), 1)}%`, names[name] ?? name];
              }}
            />
            <Area
              type="monotone"
              dataKey="p90"
              stroke={CHART.terracotta}
              strokeWidth={1.6}
              strokeDasharray="5 4"
              fill={CHART.terracotta}
              fillOpacity={0.08}
              connectNulls={false}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="planned"
              stroke={CHART.neutral}
              strokeWidth={2}
              strokeDasharray="2 4"
              connectNulls={false}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="actual"
              stroke={CHART.terracotta}
              strokeWidth={2.6}
              connectNulls={false}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="p50"
              stroke={CHART.green}
              strokeWidth={2.6}
              connectNulls={false}
              dot={false}
              isAnimationActive={false}
            />
            <ReferenceLine x={markers.planned_finish_day} stroke={CHART.neutralLight} strokeDasharray="4 4" />
            <ReferenceLine x={markers.actual_finish_day} stroke={CHART.neutral} strokeDasharray="4 4" />
            <ReferenceLine x={markers.p50_finish_day} stroke={CHART.green} strokeDasharray="3 3" />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <div className="legend-row">
        <span><i className="lg lg-dash-neutral" /> Planned</span>
        <span><i className="lg lg-actual-line" /> Actual</span>
        <span><i className="lg lg-p50-line" /> Forecast P50</span>
        <span><i className="lg lg-p90-line" /> Forecast P90</span>
      </div>
    </Card>
  );
}
