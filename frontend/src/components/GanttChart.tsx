import { useEffect, useMemo, useState } from "react";
import type { RiskTier, TimelineProject } from "../types";
import { TIER_COLORS, dayNumber, fmtDate, fmtMonthYear, fmtNum, fmtSigned, todayISO } from "../format";
import { RiskPill } from "./ui";

type Filter = "All" | RiskTier;
const FILTERS: Filter[] = ["All", "High", "Medium", "Low"];

function Detail({ label, value, sub }: { label: React.ReactNode; value: string; sub?: string }) {
  return (
    <div className="detail-item">
      <span className="detail-label">{label}</span>
      <span className="detail-value num">{value}</span>
      {sub && <span className="detail-sub">{sub}</span>}
    </div>
  );
}

function StatusBadge({ status }: { status: "Completed" | "Active" }) {
  return <span className={`gantt-status ${status === "Completed" ? "is-completed" : "is-active"}`}>{status}</span>;
}

function varianceText(days: number): string {
  return days === 0 ? "On plan" : `${fmtSigned(days, 0)} d vs plan`;
}

export default function GanttChart({ projects }: { projects: TimelineProject[] }) {
  const [filter, setFilter] = useState<Filter>("All");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const todayIso = todayISO();
  const today = dayNumber(todayIso);

  const counts = useMemo(
    () => ({
      All: projects.length,
      High: projects.filter((p) => p.risk_tier === "High").length,
      Medium: projects.filter((p) => p.risk_tier === "Medium").length,
      Low: projects.filter((p) => p.risk_tier === "Low").length,
    }),
    [projects],
  );

  const sorted = useMemo(
    () => [...projects].sort((a, b) => dayNumber(a.start_date) - dayNumber(b.start_date)),
    [projects],
  );

  const bounds = useMemo(() => {
    if (!sorted.length) return { start: 0, end: 1 };
    const start = Math.min(...sorted.map((p) => dayNumber(p.start_date)));
    const end = Math.max(
      ...sorted.map((p) =>
        Math.max(
          dayNumber(p.p90_finish_date),
          dayNumber(p.actual_finish_date),
          dayNumber(p.planned_finish_date),
          p.status === "Active" ? today : 0,
        ),
      ),
    );
    return { start, end: Math.max(end, start + 60) };
  }, [sorted, today]);

  const visible = useMemo(
    () => sorted.filter((p) => filter === "All" || p.risk_tier === filter),
    [sorted, filter],
  );

  useEffect(() => {
    if (selectedId && visible.some((p) => p.project_id === selectedId)) return;
    const preferred = visible.find((p) => p.risk_tier === "High") ?? visible[0];
    setSelectedId(preferred ? preferred.project_id : null);
  }, [visible, selectedId]);

  const selected = visible.find((p) => p.project_id === selectedId) ?? null;
  const span = bounds.end - bounds.start;
  const pos = (iso: string) => ((dayNumber(iso) - bounds.start) / span) * 100;

  const ticks = useMemo(() => {
    const n = 5;
    return Array.from({ length: n + 1 }, (_, i) => {
      const day = bounds.start + Math.round((span * i) / n);
      const iso = new Date(day * 86_400_000).toISOString().slice(0, 10);
      return { left: (i / n) * 100, label: fmtMonthYear(iso), key: iso };
    });
  }, [bounds, span]);

  const todayLeft = today > bounds.start && today < bounds.end ? ((today - bounds.start) / span) * 100 : null;
  const selectedVariance = selected
    ? selected.variance_days ?? dayNumber(selected.actual_finish_date) - dayNumber(selected.planned_finish_date)
    : null;

  return (
    <div className="gantt">
      <div className="gantt-toolbar">
        <div className="chip-row" role="tablist" aria-label="Filter sites by risk tier">
          {FILTERS.map((f) => (
            <button
              key={f}
              type="button"
              role="tab"
              aria-selected={filter === f}
              className={`chip ${filter === f ? "is-active" : ""}`}
              onClick={() => setFilter(f)}
            >
              {f === "All" ? "All sites" : `${f} risk`}
              <span className="chip-count">{counts[f]}</span>
            </button>
          ))}
        </div>
        <div className="gantt-legend">
          <span><i className="lg lg-plan" /> Planned</span>
          <span><i className="lg lg-now" /> Current / Actual</span>
          {visible.some((p) => p.status === "Active") ? (
            <span><i className="lg lg-window" /> P10–P90 forecast</span>
          ) : (
            <span><i className="lg lg-var" /> Variance (Actual − Plan)</span>
          )}
          <span><i className="lg lg-p50" /> P50</span>
        </div>
      </div>

      {selected && selectedVariance !== null && (
        <div className="gantt-detail" style={{ borderLeftColor: TIER_COLORS[selected.risk_tier] }}>
          <div className="gantt-detail-top">
            <span className="gantt-detail-name" title={selected.project_name}>{selected.project_name}</span>
            <StatusBadge status={selected.status} />
            <RiskPill tier={selected.risk_tier} pct={selected.delay_probability_pct} size="sm" />
            <span className="gantt-detail-meta" title={[selected.project_type, selected.region, selected.phase].filter(Boolean).join(" · ")}>
              {[selected.project_type, selected.region, selected.phase].filter(Boolean).join(" · ")}
            </span>
          </div>
          {selected.status === "Completed" ? (
            <div className="gantt-detail-grid">
              <Detail label="Actual finish" value={fmtDate(selected.actual_finish_date)} sub={varianceText(selectedVariance)} />
              <Detail
                label="Variance (Actual − Plan)"
                value={`${fmtSigned(selectedVariance, 0)} d`}
                sub={selectedVariance > 0 ? "Later than plan" : selectedVariance < 0 ? "Earlier than plan" : "On plan"}
              />
              <Detail
                label={
                  <>
                    Model P50 · at report{" "}
                    <span className="gantt-retro-tag" title="Historical held-out site. The model forecast was made at the report date, before actual completion.">Retrospective</span>
                  </>
                }
                value={fmtDate(selected.p50_finish_date)}
                sub={`${fmtNum(selected.p50_days, 1)} d delay · P10–P90 ${fmtNum(selected.p10_days, 1)}–${fmtNum(selected.p90_days, 1)} d`}
              />
              <Detail label="Planned finish" value={fmtDate(selected.planned_finish_date)} sub={`${fmtNum(selected.planned_duration_days, 0)} day plan`} />
            </div>
          ) : (
            <div className="gantt-detail-grid">
              <Detail
                label="Expected delay · P50"
                value={`${fmtNum(selected.p50_days, 1)} d`}
                sub={`P10–P90 ${fmtNum(selected.p10_days, 1)}–${fmtNum(selected.p90_days, 1)} d`}
              />
              <Detail label="Planned finish" value={fmtDate(selected.planned_finish_date)} sub={`${fmtNum(selected.planned_duration_days, 0)} day plan`} />
              <Detail label="P50 forecast" value={fmtDate(selected.p50_finish_date)} sub={`P90 ${fmtDate(selected.p90_finish_date)}`} />
              <Detail label="Last report" value={fmtDate(selected.report_date)} sub={`${fmtNum(selected.elapsed_days, 0)} of ${fmtNum(selected.planned_duration_days, 0)} days`} />
            </div>
          )}
          <span className="gantt-detail-note">
            P50 is the primary expected delay. P10–P90 uses the same days on the bar: {fmtNum(selected.p10_days, 1)}–{fmtNum(selected.p90_days, 1)} d.
            {selected.point_model_days !== undefined && ` Point model diagnostic: ${fmtNum(selected.point_model_days, 1)} d.`}
          </span>
        </div>
      )}

      <div className="gantt-axis">
        <div className="gantt-label gantt-axis-spacer" />
        <div className="gantt-axis-track">
          {ticks.map((t) => (
            <span key={t.key} className="gantt-tick" style={{ left: `${t.left}%` }}>
              {t.label}
            </span>
          ))}
        </div>
      </div>

      <div className="gantt-scroll">
        {visible.map((p) => {
          const completed = p.status === "Completed";
          const left = pos(p.start_date);
          const planned = pos(p.planned_finish_date);
          const p10 = pos(p.p10_finish_date);
          const p50 = pos(p.p50_finish_date);
          const p90 = pos(p.p90_finish_date);
          const variance = p.variance_days ?? dayNumber(p.actual_finish_date) - dayNumber(p.planned_finish_date);
          const cycleEnd = completed ? p.actual_finish_date : p.report_date || todayIso;
          const cycleEndDay = Math.max(dayNumber(cycleEnd), dayNumber(p.start_date));
          const cycleEndPct = ((cycleEndDay - bounds.start) / span) * 100;
          const actualPct = pos(p.actual_finish_date);
          const active = p.project_id === selectedId;
          const title = completed
            ? `${p.project_name} — Completed, plan ${fmtDate(p.planned_finish_date)}, actual ${fmtDate(p.actual_finish_date)} (${varianceText(variance)})`
            : `${p.project_name} — Active, plan ${fmtDate(p.planned_finish_date)}, P50 ${fmtDate(p.p50_finish_date)}, P10–P90 ${fmtNum(p.p10_days, 1)}–${fmtNum(p.p90_days, 1)} d`;
          return (
            <button
              type="button"
              key={p.project_id}
              className={`gantt-row ${active ? "is-active" : ""}`}
              onClick={() => setSelectedId(p.project_id)}
              title={title}
            >
              <span className="gantt-label">
                <span className="gantt-name" title={p.project_name}>{p.project_name}</span>
                <span className="gantt-meta">
                  <StatusBadge status={p.status} />
                  {completed && (
                    <span className={`gantt-var ${variance > 0 ? "is-late" : "is-ok"}`}>{variance === 0 ? "On plan" : `${fmtSigned(variance, 0)} d`}</span>
                  )}
                  <span className="gantt-meta-text" title={[p.project_type, p.region].filter(Boolean).join(" · ")}>{[p.project_type, p.region].filter(Boolean).join(" · ")}</span>
                </span>
              </span>
              <span className="gantt-track">
                <span className="gantt-lane gantt-lane-plan">
                  <span className="gantt-plan-bar" style={{ left: `${left}%`, width: `${Math.max(planned - left, 0.8)}%` }} />
                </span>
                <span className="gantt-lane gantt-lane-cycle">
                  <span
                    className={`gantt-window ${completed ? "is-retrospective" : ""}`}
                    style={{ left: `${p10}%`, width: `${Math.max(p90 - p10, 1.2)}%` }}
                  />
                  <span
                    className={`gantt-actualbar ${completed ? "is-completed" : ""}`}
                    style={{ left: `${left}%`, width: `${Math.max(cycleEndPct - left, 0.8)}%` }}
                  />
                  <span className="gantt-p50" style={{ left: `${p50}%`, background: TIER_COLORS[p.risk_tier] }} />
                  {completed && <span className="gantt-actual-end" style={{ left: `${actualPct}%` }} />}
                </span>
              </span>
            </button>
          );
        })}
        {todayLeft !== null && (
          <span className="gantt-today" style={{ left: `calc(224px + (100% - 238px) * ${todayLeft / 100})` }}>
            <em>Today</em>
          </span>
        )}
      </div>
    </div>
  );
}
