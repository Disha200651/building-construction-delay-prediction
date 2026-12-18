import { useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BookmarkPlus,
  CheckCircle2,
  ChevronDown,
  Download,
  FileSpreadsheet,
  Info,
  LoaderCircle,
  Upload,
} from "lucide-react";
import { apiDownload, apiPost, apiUpload, apiUrl, type ApiFieldError } from "../api";
import type { BatchResult, BatchRow, RiskTier } from "../types";
import { CHART, fmtDate, fmtInt, fmtNum, fmtDateTime } from "../format";
import { Card, ErrorBanner, RiskPill } from "../components/ui";

type SortKey =
  | "row_number"
  | "project_id"
  | "delay_probability_pct"
  | "predicted_delay_days"
  | "p10_days"
  | "p50_days"
  | "p90_days"
  | "risk_tier"
  | "predicted_completion_date";

const TIER_RANK: Record<RiskTier, number> = { Low: 1, Medium: 2, High: 3 };

const COLUMNS: { key: SortKey; label: string; align?: "num" }[] = [
  { key: "row_number", label: "#", align: "num" },
  { key: "project_id", label: "Site" },
  { key: "risk_tier", label: "Risk" },
  { key: "delay_probability_pct", label: "Delay risk", align: "num" },
  { key: "predicted_delay_days", label: "Predicted delay", align: "num" },
  { key: "p10_days", label: "P10–P90", align: "num" },
  { key: "predicted_completion_date", label: "Forecast finish" },
];

export default function BatchScoring() {
  const [result, setResult] = useState<BatchResult | null>(null);
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<{ message: string; errors: ApiFieldError[] } | null>(null);
  const [exporting, setExporting] = useState(false);
  const [savingPortfolio, setSavingPortfolio] = useState(false);
  const [savedPortfolio, setSavedPortfolio] = useState<{ saved: number; tracked_total: number } | null>(null);
  const [sort, setSort] = useState<{ key: SortKey; dir: "asc" | "desc" }>({ key: "delay_probability_pct", dir: "desc" });
  const inputRef = useRef<HTMLInputElement | null>(null);

  async function handleFile(file: File) {
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".csv") && !lower.endsWith(".txt")) {
      setResult(null);
      setError({ message: "Unsupported file type. Upload a .csv file.", errors: [] });
      return;
    }
    setUploading(true);
    setError(null);
    setResult(null);
    setSavedPortfolio(null);
    try {
      const res = await apiUpload<BatchResult>("/api/batch-score", file);
      setResult(res);
      setSort({ key: "delay_probability_pct", dir: "desc" });
    } catch (err: any) {
      setError({ message: err?.message ?? "Upload failed", errors: err?.errors ?? [] });
    } finally {
      setUploading(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  function toggleSort(key: SortKey) {
    setSort((cur) => (cur.key === key ? { key, dir: cur.dir === "asc" ? "desc" : "asc" } : { key, dir: key === "project_id" || key === "predicted_completion_date" ? "asc" : "desc" }));
  }

  const sortedRows = useMemo(() => {
    if (!result) return [];
    const rows = [...result.rows];
    const dir = sort.dir === "asc" ? 1 : -1;
    rows.sort((a, b) => {
      const av = sort.key === "risk_tier" ? TIER_RANK[a.risk_tier] : (a[sort.key as keyof BatchRow] as number | string | null);
      const bv = sort.key === "risk_tier" ? TIER_RANK[b.risk_tier] : (b[sort.key as keyof BatchRow] as number | string | null);
      if (av === null || av === undefined) return 1;
      if (bv === null || bv === undefined) return -1;
      if (typeof av === "number" && typeof bv === "number") return (av - bv) * dir;
      return String(av).localeCompare(String(bv)) * dir;
    });
    return rows;
  }, [result, sort]);

  async function handleExport() {
    if (!result) return;
    setExporting(true);
    try {
      await apiDownload(result.export_url, `sitepulse_scored_${result.run_id}.csv`);
    } catch (err: any) {
      setError({ message: err?.message ?? "Export failed", errors: [] });
    } finally {
      setExporting(false);
    }
  }

  function handleExportJson() {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `sitepulse_scored_${result.run_id}.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1500);
  }

  async function handleSavePortfolio() {
    if (!result) return;
    setSavingPortfolio(true);
    try {
      const res = await apiPost<{ saved: number; tracked_total: number }>(
        result.save_url ?? `/api/batch-score/${result.run_id}/save`,
        {},
      );
      setSavedPortfolio(res);
    } catch (err: any) {
      setError({ message: err?.message ?? "Could not save batch to portfolio", errors: [] });
    } finally {
      setSavingPortfolio(false);
    }
  }

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <span className="eyebrow">Batch Scoring</span>
          <h1>Score a Site Register</h1>
        </div>
        <div className="head-chips">
          <a className="btn btn-secondary btn-sm" href={apiUrl("/api/batch-template")}>
            <Download size={14} /> Sample template
          </a>
        </div>
      </header>

      <Card
        title="CSV Upload"
        icon={<FileSpreadsheet size={17} />}
        subtitle="UTF-8 / BOM safe · missing values imputed with training medians"
      >
        <div
          className={`dropzone ${dragging ? "is-dragging" : ""} ${uploading ? "is-busy" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const file = e.dataTransfer.files?.[0];
            if (file) void handleFile(file);
          }}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
          }}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".csv,.txt,text/csv"
            className="visually-hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleFile(file);
            }}
          />
          <span className="dropzone-icon">
            {uploading ? <LoaderCircle size={26} className="spin" /> : <Upload size={26} />}
          </span>
          <span className="dropzone-title">{uploading ? "Scoring rows…" : "Drop a CSV here or click to browse"}</span>
          <span className="dropzone-meta">17 input columns · max 5 MB · 5,000 rows</span>
          <div className="dropzone-chips">
            <span className="chip-plain">Phase · Type · Region</span>
            <span className="chip-plain">Budget &amp; schedule</span>
            <span className="chip-plain">Workforce · Materials · Weather</span>
          </div>
        </div>

        {error && (
          <div className="mt-12">
            <ErrorBanner message={error.message} errors={error.errors} />
          </div>
        )}
      </Card>

      {result && (
        <>
          <div className="batch-summary">
            <span className="badge badge-ok">
              <CheckCircle2 size={14} /> Schema valid
            </span>
            <span className="summary-chip">
              <strong className="num">{fmtInt(result.summary.rows_scored)}</strong> / {fmtInt(result.summary.rows_total)} rows scored
            </span>
            <span className="summary-chip">
              <strong className="num" style={{ color: CHART.brick }}>{fmtInt(result.summary.risk_counts.High)}</strong> high risk
            </span>
            <span className="summary-chip">
              <strong className="num">{fmtNum(result.summary.avg_predicted_delay_days, 1)} d</strong> avg. predicted delay
            </span>
            <span className="summary-chip">
              <strong className="num">{fmtNum(result.summary.avg_delay_probability_pct, 1)}%</strong> avg. delay risk
            </span>
            <span className={`badge ${result.warnings.length ? "badge-warn" : "badge-ok"}`}>
              {result.warnings.length ? <AlertTriangle size={13} /> : <CheckCircle2 size={13} />}
              {result.warnings.length} warning{result.warnings.length === 1 ? "" : "s"}
            </span>
            {savedPortfolio && (
              <span className="badge badge-ok">
                <CheckCircle2 size={13} /> Saved {fmtInt(savedPortfolio.saved)} · {fmtInt(savedPortfolio.tracked_total)} tracked
              </span>
            )}
            <span className="batch-file" title={result.filename}>
              {result.filename} · {fmtDateTime(result.scored_at)}
            </span>
            <div className="batch-actions">
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={handleSavePortfolio}
                disabled={savingPortfolio || savedPortfolio !== null}
              >
                {savingPortfolio ? <LoaderCircle size={14} className="spin" /> : savedPortfolio ? <CheckCircle2 size={14} /> : <BookmarkPlus size={14} />}
                {savedPortfolio ? "Saved to Portfolio" : "Save to Portfolio"}
              </button>
              <button type="button" className="btn btn-secondary btn-sm" onClick={handleExport} disabled={exporting}>
                {exporting ? <LoaderCircle size={14} className="spin" /> : <Download size={14} />} Export CSV
              </button>
              <button type="button" className="btn btn-secondary btn-sm" onClick={handleExportJson}>
                <Download size={14} /> Export JSON
              </button>
            </div>
          </div>

          <Card
            title="Scored Sites"
            icon={<FileSpreadsheet size={17} />}
            subtitle="Click a column header to sort"
            action={<span className="unit-chip">{sortedRows.length} rows</span>}
          >
            <div className="table-scroll table-scroll-tall">
              <table className="table">
                <thead>
                  <tr>
                    {COLUMNS.map((col) => (
                      <th key={col.label} className={col.align === "num" ? "num" : ""}>
                        <button
                          type="button"
                          className={`th-sort ${sort.key === col.key ? "is-sorted" : ""}`}
                          onClick={() => toggleSort(col.key)}
                        >
                          {col.label}
                          <ChevronDown
                            size={13}
                            className={sort.key === col.key ? (sort.dir === "asc" ? "chev is-asc" : "chev") : "chev is-idle"}
                          />
                        </button>
                      </th>
                    ))}
                    <th>Top driver</th>
                  </tr>
                </thead>
                <tbody>
                  {sortedRows.map((r) => (
                    <tr key={`${r.row_number}-${r.project_id}`}>
                      <td className="num muted">{r.row_number}</td>
                      <td>
                        <span className="cell-strong">{r.project_name}</span>
                        <span className="cell-sub">{r.project_id}</span>
                      </td>
                      <td>
                        <div className="cell-pill">
                          <RiskPill tier={r.risk_tier} size="sm" />
                        </div>
                        <span className="cell-sub">
                          {[r.phase, r.region].filter(Boolean).join(" · ") || "—"}
                        </span>
                      </td>
                      <td className="num cell-strong">{fmtNum(r.delay_probability_pct, 1)}%</td>
                      <td className="num">
                        <span className="cell-strong">{fmtNum(r.p50_days, 1)} d</span>
                        <span className="cell-sub">Point model {fmtNum(r.point_model_days ?? r.predicted_delay_days, 1)} d</span>
                      </td>
                      <td className="num muted">
                        {fmtNum(r.p10_days, 1)}–{fmtNum(r.p90_days, 1)} d
                      </td>
                      <td>
                        <span className="cell-strong">{fmtDate(r.forecast_completion_date ?? r.predicted_completion_date)}</span>
                        <span className="cell-sub">Plan {fmtDate(r.planned_completion_date)}</span>
                      </td>
                      <td className="cell-driver" title={r.top_drivers.map((d) => d.text).join(" · ")}>
                        {r.top_driver || "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card
            title="Validation Log"
            icon={<Info size={17} />}
            subtitle="Repairs applied before scoring · target columns ignored"
            action={<span className={`badge ${result.warnings.length ? "badge-warn" : "badge-ok"}`}>{result.warnings.length} entries</span>}
          >
            {result.warnings.length === 0 && result.issues.length === 0 ? (
              <div className="empty-inline">
                <CheckCircle2 size={18} />
                <span>All rows passed validation with no repairs needed.</span>
              </div>
            ) : (
              <>
                <ul className="warning-list">
                  {result.warnings.map((w, i) => (
                    <li key={i} className={`warning-item is-${w.level}`}>
                      {w.level === "warning" ? <AlertTriangle size={15} /> : <Info size={15} />}
                      <span className="warning-text">{w.message}</span>
                      {w.count > 1 && <span className="chip-count">{w.count}</span>}
                    </li>
                  ))}
                </ul>
                {result.issues.length > 0 && (
                  <div className="table-scroll issues-table">
                    <table className="table table-compact">
                      <thead>
                        <tr>
                          <th className="num">Row</th>
                          <th>Field</th>
                          <th>Issue</th>
                          <th>Action</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.issues.map((it, i) => (
                          <tr key={i}>
                            <td className="num muted">{it.row}</td>
                            <td>
                              <code className="code-chip">{it.field}</code>
                            </td>
                            <td>{it.issue}</td>
                            <td className="muted">{it.action}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </>
            )}
          </Card>
        </>
      )}
    </div>
  );
}
