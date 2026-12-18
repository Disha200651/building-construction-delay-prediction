import { useEffect, useRef, useState } from "react";
import {
  ArrowDownToLine,
  ArrowRight,
  BookmarkPlus,
  Building2,
  Check,
  CloudRain,
  GitBranch,
  Gauge,
  Layers,
  LoaderCircle,
  Package,
  RotateCcw,
  Users,
} from "lucide-react";
import { apiPost } from "../api";
import type {
  AdjustmentState,
  Prediction,
  ProjectInput,
  SavedProject,
  Simulation,
} from "../types";
import {
  PHASES,
  PROJECT_TYPES,
  REGIONS,
  TIER_COLORS,
  fmtDate,
  fmtMoney,
  fmtNum,
  fmtSigned,
  todayISO,
} from "../format";
import {
  Card,
  ErrorBanner,
  LoadingBlock,
  NumberField,
  RiskPill,
  SelectField,
  SliderField,
  Toggle,
} from "../components/ui";
import RiskGauge from "../components/RiskGauge";
import ShapDrivers from "../components/ShapDrivers";

function buildSample(): ProjectInput {
  return {
    project_name: "Ganga Commercial Tower",
    start_date: "2025-06-02",
    phase: "MEP",
    project_type: "Commercial",
    region: "Mumbai",
    budget: 84000000,
    actual_spend: 47200000,
    planned_duration_days: 300,
    elapsed_days: 165,
    worker_count: 134,
    planned_workers: 150,
    material_availability_pct: 90.5,
    material_delivery_delay_days: 5,
    temperature_c: 28,
    humidity_pct: 74,
    rainfall_mm: 28,
    equipment_utilization_pct: 82,
    task_progress_pct: 48,
    planned_progress_pct: 53,
  };
}

const DEFAULT_ADJ: AdjustmentState = {
  worker_change_pct: 15,
  material_availability_delta_pp: 6,
  material_delivery_delay_delta_days: -3,
  equipment_utilization_delta_pp: 6,
  rainfall_change_pct: 0,
};

type Mitigation = { id: string; label: string; adj: AdjustmentState };

const MITIGATIONS: Mitigation[] = [
  {
    id: "crew",
    label: "+15 Crew",
    adj: {
      worker_change_pct: 15,
      material_availability_delta_pp: 0,
      material_delivery_delay_delta_days: 0,
      equipment_utilization_delta_pp: 0,
      rainfall_change_pct: 0,
    },
  },
  {
    id: "steel",
    label: "Expedite Steel -4d",
    adj: {
      worker_change_pct: 0,
      material_availability_delta_pp: 4,
      material_delivery_delay_delta_days: -4,
      equipment_utilization_delta_pp: 0,
      rainfall_change_pct: 0,
    },
  },
  {
    id: "shift",
    label: "Add Shift",
    adj: {
      worker_change_pct: 30,
      material_availability_delta_pp: 0,
      material_delivery_delay_delta_days: 0,
      equipment_utilization_delta_pp: 10,
      rainfall_change_pct: 0,
    },
  },
];

function TextField({
  label,
  value,
  onChange,
  type = "text",
  placeholder,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  type?: "text" | "date";
  placeholder?: string;
}) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      <input
        className="input"
        type={type}
        value={value}
        placeholder={placeholder}
        onChange={(e) => onChange(e.target.value)}
      />
    </label>
  );
}

function RangeTrack({ p10, p50, p90 }: { p10: number; p50: number; p90: number }) {
  const max = Math.max(p90, p50, 1) * 1.08;
  const left = Math.max(0, Math.min(100, (p10 / max) * 100));
  const width = Math.max(2, ((p90 - p10) / max) * 100);
  const mid = Math.max(0, Math.min(100, (p50 / max) * 100));
  return (
    <div className="range-track-wrap">
      <div className="range-track">
        <span className="range-band" style={{ left: `${left}%`, width: `${width}%` }} />
        <span className="range-mid" style={{ left: `${mid}%` }} />
      </div>
      <div className="range-labels num">
        <span>P10 {fmtNum(p10, 1)} d</span>
        <span>P50 {fmtNum(p50, 1)} d</span>
        <span>P90 {fmtNum(p90, 1)} d</span>
      </div>
    </div>
  );
}

export default function PredictSimulate() {
  const [form, setForm] = useState<ProjectInput>(buildSample);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [predicting, setPredicting] = useState(true);
  const [predictError, setPredictError] = useState<string | null>(null);

  const [whatIf, setWhatIf] = useState(false);
  const [adj, setAdj] = useState<AdjustmentState>(DEFAULT_ADJ);
  const [sim, setSim] = useState<Simulation | null>(null);
  const [simming, setSimming] = useState(false);
  const [simError, setSimError] = useState<string | null>(null);

  const [savingSite, setSavingSite] = useState(false);
  const [savingScenario, setSavingScenario] = useState(false);
  const [savedProjectId, setSavedProjectId] = useState<number | null>(null);
  const [toast, setToast] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [activeChip, setActiveChip] = useState<string | null>(null);
  const [simNonce, setSimNonce] = useState(0);

  const predictSeq = useRef(0);
  const simSeq = useRef(0);

  function setField<K extends keyof ProjectInput>(key: K, value: ProjectInput[K]) {
    setForm((prev) => ({ ...prev, [key]: value }));
    if (savedProjectId !== null) setSavedProjectId(null);
  }

  // Live prediction (debounced)
  useEffect(() => {
    const id = ++predictSeq.current;
    const controller = new AbortController();
    setPredicting(true);
    const timer = window.setTimeout(async () => {
      try {
        const res = await apiPost<Prediction>("/api/predict", form, controller.signal);
        if (id === predictSeq.current) {
          setPrediction(res);
          setPredictError(null);
        }
      } catch (err: any) {
        if (id === predictSeq.current && err?.name !== "AbortError") {
          setPredictError(err?.message ?? "Prediction failed");
        }
      } finally {
        if (id === predictSeq.current) setPredicting(false);
      }
    }, 300);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [form]);

  // What-if simulation (debounced)
  useEffect(() => {
    if (!whatIf) {
      simSeq.current++;
      return;
    }
    const id = ++simSeq.current;
    const controller = new AbortController();
    setSimming(true);
    const timer = window.setTimeout(async () => {
      try {
        const res = await apiPost<Simulation>("/api/simulate", { project: form, adjustments: adj }, controller.signal);
        if (id === simSeq.current) {
          setSim(res);
          setSimError(null);
        }
      } catch (err: any) {
        if (id === simSeq.current && err?.name !== "AbortError") {
          setSimError(err?.message ?? "Simulation failed");
        }
      } finally {
        if (id === simSeq.current) setSimming(false);
      }
    }, 320);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [form, whatIf, adj, simNonce]);

  function showToast(next: { kind: "ok" | "err"; text: string }) {
    setToast(next);
    window.setTimeout(() => {
      setToast((cur) => (cur === next ? null : cur));
    }, 3600);
  }

  function resetSample() {
    setForm(buildSample());
    setPrediction(null);
    setPredictError(null);
    setSim(null);
    setToast(null);
    setSavedProjectId(null);
    setActiveChip(null);
    setWhatIf(false);
  }

  function applyMitigation(chip: Mitigation) {
    setWhatIf(true);
    setAdj(chip.adj);
    setActiveChip(chip.id);
    setSimNonce((n) => n + 1);
  }

  function updateAdj(patch: Partial<AdjustmentState>) {
    setActiveChip(null);
    setAdj((a) => ({ ...a, ...patch }));
  }

  async function saveSite() {
    if (!prediction) return;
    setSavingSite(true);
    try {
      const res = await apiPost<SavedProject>("/api/projects", {
        name: form.project_name?.trim() || undefined,
        project: form,
      });
      setSavedProjectId(res.id);
      showToast({ kind: "ok", text: `Saved “${res.name}” to the portfolio` });
    } catch (err: any) {
      showToast({ kind: "err", text: err?.message ?? "Could not save site" });
    } finally {
      setSavingSite(false);
    }
  }

  async function saveScenario() {
    setSavingScenario(true);
    try {
      const res = await apiPost<Simulation>("/api/simulate", {
        project: form,
        adjustments: adj,
        save_scenario: true,
        scenario_name: `${form.project_name?.trim() || "Project"} — What-If`,
        saved_project_id: savedProjectId ?? undefined,
      });
      setSim(res);
      showToast({ kind: "ok", text: "Scenario saved" });
    } catch (err: any) {
      showToast({ kind: "err", text: err?.message ?? "Could not save scenario" });
    } finally {
      setSavingScenario(false);
    }
  }

  const progressGap = form.planned_progress_pct - form.task_progress_pct;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <span className="eyebrow">Predict &amp; Simulate</span>
          <h1>Site Delay Forecast</h1>
        </div>
        <div className="head-chips">
          <span className="chip-plain">
            <Layers size={14} /> SHAP drivers
          </span>
          <span className="chip-plain">P10–P90 quantile range</span>
          <button type="button" className="btn btn-secondary btn-sm" onClick={resetSample}>
            <RotateCcw size={14} /> Reset sample
          </button>
        </div>
      </header>

      <div className="predict-grid">
        {/* ------------------------------------------------------------ form */}
        <div className="predict-form">
          <Card title="Scope & Budget" icon={<Building2 size={17} />}>
            <div className="form-grid">
              <div className="span-2">
                <TextField label="Project name" value={form.project_name ?? ""} onChange={(v) => setField("project_name", v)} placeholder="Site name" />
              </div>
              <SelectField label="Phase" value={form.phase} onChange={(v) => setField("phase", v)} options={PHASES} />
              <SelectField label="Project type" value={form.project_type} onChange={(v) => setField("project_type", v)} options={PROJECT_TYPES} />
              <SelectField label="Region" value={form.region} onChange={(v) => setField("region", v)} options={REGIONS} />
              <TextField
                label="Start date"
                type="date"
                value={form.start_date ?? ""}
                onChange={(v) => setField("start_date", v || todayISO())}
              />
              <NumberField label="Budget" value={form.budget} onChange={(v) => setField("budget", v)} min={0} step={500000} prefix="₹" hint={fmtMoney(form.budget)} />
              <NumberField label="Actual spend" value={form.actual_spend} onChange={(v) => setField("actual_spend", v)} min={0} step={250000} prefix="₹" hint={`${fmtMoney(form.actual_spend)} · cost burn ${fmtNum((form.actual_spend / Math.max(form.budget, 1)) * 100, 0)}%`} />
              <NumberField label="Planned duration" value={form.planned_duration_days} onChange={(v) => setField("planned_duration_days", v)} min={1} max={5000} step={1} suffix="days" />
              <NumberField label="Elapsed" value={form.elapsed_days} onChange={(v) => setField("elapsed_days", v)} min={0} max={form.planned_duration_days + 1000} step={1} suffix="days" hint={`Time used ${fmtNum((form.elapsed_days / Math.max(form.planned_duration_days, 1)) * 100, 0)}%`} />
            </div>
          </Card>

          <Card title="Workforce & Progress" icon={<Users size={17} />} action={<span className={`unit-chip ${progressGap > 0 ? "is-warn" : ""}`}>Gap {fmtSigned(progressGap, 1)} pts</span>}>
            <div className="form-grid">
              <NumberField label="Planned workers" value={form.planned_workers} onChange={(v) => setField("planned_workers", v)} min={1} step={1} />
              <NumberField
                label="On-site workers"
                value={form.worker_count}
                onChange={(v) => setField("worker_count", v)}
                min={0}
                step={1}
                hint={`${fmtNum((form.worker_count / Math.max(form.planned_workers, 1)) * 100, 0)}% of plan`}
              />
              <SliderField label="Task progress" value={form.task_progress_pct} onChange={(v) => setField("task_progress_pct", v)} min={0} max={100} step={0.5} unit="%" digits={1} />
              <SliderField label="Planned progress" value={form.planned_progress_pct} onChange={(v) => setField("planned_progress_pct", v)} min={0} max={100} step={0.5} unit="%" digits={1} />
              <div className="span-2">
                <SliderField label="Equipment utilization" value={form.equipment_utilization_pct} onChange={(v) => setField("equipment_utilization_pct", v)} min={0} max={100} step={1} unit="%" digits={0} />
              </div>
            </div>
          </Card>

          <Card title="Materials" icon={<Package size={17} />}>
            <div className="form-grid">
              <SliderField label="Material availability" value={form.material_availability_pct} onChange={(v) => setField("material_availability_pct", v)} min={0} max={100} step={0.5} unit="%" digits={1} />
              <SliderField label="Delivery delay" value={form.material_delivery_delay_days} onChange={(v) => setField("material_delivery_delay_days", v)} min={0} max={30} step={0.5} unit=" days" digits={1} />
            </div>
          </Card>

          <Card title="Weather" icon={<CloudRain size={17} />}>
            <div className="form-grid">
              <SliderField label="Rainfall" value={form.rainfall_mm} onChange={(v) => setField("rainfall_mm", v)} min={0} max={250} step={1} unit=" mm" digits={0} />
              <SliderField label="Humidity" value={form.humidity_pct} onChange={(v) => setField("humidity_pct", v)} min={20} max={100} step={1} unit="%" digits={0} />
              <div className="span-2">
                <SliderField label="Temperature" value={form.temperature_c} onChange={(v) => setField("temperature_c", v)} min={-10} max={48} step={0.5} unit=" °C" digits={1} />
              </div>
            </div>
          </Card>
        </div>

        {/* ---------------------------------------------------------- results */}
        <div className="predict-result">
          <Card
            title="Risk Assessment"
            icon={<Gauge size={17} />}
            action={
              <span className={`live-chip ${predicting ? "is-busy" : ""}`}>
                <span className="live-dot" />
                {predicting ? "Scoring" : "Live model"}
              </span>
            }
          >
            {predictError && !prediction && <ErrorBanner message={predictError} />}
            {!prediction && !predictError && <LoadingBlock label="Scoring project" />}
            {prediction && (
              <div className={`result-body ${predicting ? "is-updating" : ""}`}>
                <div className="risk-top">
                  <RiskGauge probabilityPct={prediction.delay_probability_pct} tier={prediction.risk_tier} />
                  <div className="risk-side">
                    <RiskPill tier={prediction.risk_tier} />
                    <span className="risk-side-label">Expected delay · P50</span>
                    <div className="risk-big num">
                      {fmtNum(prediction.p50_days, 1)}
                      <span className="risk-big-unit">days</span>
                    </div>
                    <span className="range-pill">
                      <ArrowDownToLine size={13} /> P10–P90 · {fmtNum(prediction.p10_days, 1)}–{fmtNum(prediction.p90_days, 1)} days
                    </span>
                    <div className="risk-completion">
                      <div>
                        <span className="detail-label">Forecast completion · P50</span>
                        <span className="detail-value num">{fmtDate(prediction.forecast_completion_date ?? prediction.predicted_completion_date)}</span>
                      </div>
                      <div>
                        <span className="detail-label">Planned finish</span>
                        <span className="detail-value num">{fmtDate(prediction.planned_completion_date)}</span>
                      </div>
                    </div>
                  </div>
                </div>
                <RangeTrack p10={prediction.p10_days} p50={prediction.p50_days} p90={prediction.p90_days} />
                <div className="risk-foot">
                  <span>
                    Point model (diagnostic) <strong className="num">{fmtNum(prediction.point_model_days, 1)} d</strong>
                  </span>
                  <span>
                    Delay probability <strong className="num">{fmtNum(prediction.delay_probability_pct, 1)}%</strong>
                  </span>
                  <span>
                    Model <strong>v{prediction.model_version}</strong>
                  </span>
                </div>
              </div>
            )}
            {predictError && prediction && <ErrorBanner message={predictError} />}
          </Card>

          <Card
            title="Why This Score"
            icon={<Layers size={17} />}
            subtitle="Top SHAP drivers · delay days & risk"
            action={predicting && prediction ? <LoaderCircle size={15} className="spin muted-icon" /> : undefined}
          >
            {prediction ? <ShapDrivers drivers={prediction.drivers} /> : <LoadingBlock label="Computing drivers" />}
          </Card>

          <Card
            title="What-If Simulation"
            icon={<GitBranch size={17} />}
            action={
              <label className="whatif-toggle">
                <span className="whatif-label">What-If</span>
                <Toggle
                  checked={whatIf}
                  onChange={(next) => {
                    setWhatIf(next);
                    if (!next) setActiveChip(null);
                  }}
                  label="Enable what-if simulation"
                />
              </label>
            }
          >
            <div className="mitigation-row">
              <span className="mitigation-title">One-click mitigations</span>
              <div className="chip-row">
                {MITIGATIONS.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    className={`chip mitigation-chip ${activeChip === m.id ? "is-active" : ""}`}
                    aria-pressed={activeChip === m.id}
                    onClick={() => applyMitigation(m)}
                    disabled={!prediction || predicting}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>
            {!whatIf ? (
              <div className="whatif-off">
                <GitBranch size={16} />
                <span>Pick a mitigation chip or enable What-If to compare scenarios.</span>
              </div>
            ) : (
              <>
                <div className="form-grid whatif-grid">
                  <SliderField compact label="Extra workforce" value={adj.worker_change_pct} onChange={(v) => updateAdj({ worker_change_pct: v })} min={-20} max={60} step={5} unit="%" digits={0} />
                  <SliderField compact label="Material availability" value={adj.material_availability_delta_pp} onChange={(v) => updateAdj({ material_availability_delta_pp: v })} min={0} max={30} step={1} unit=" pp" digits={0} />
                  <SliderField compact label="Faster delivery" value={-adj.material_delivery_delay_delta_days} onChange={(v) => updateAdj({ material_delivery_delay_delta_days: -v })} min={0} max={14} step={1} unit=" days" digits={0} />
                  <SliderField compact label="Equipment use" value={adj.equipment_utilization_delta_pp} onChange={(v) => updateAdj({ equipment_utilization_delta_pp: v })} min={0} max={20} step={1} unit=" pp" digits={0} />
                </div>

                {simError && <ErrorBanner message={simError} />}
                {!sim && !simError && <LoadingBlock label="Simulating adjustments" />}
                {sim && (
                  <div className={`whatif-result ${simming ? "is-updating" : ""}`}>
                    <div className="whatif-compare">
                      <div className="whatif-col">
                        <span className="detail-label">Baseline</span>
                        <span className="whatif-prob num">{fmtNum(sim.baseline.delay_probability_pct, 1)}%</span>
                        <RiskPill tier={sim.baseline.risk_tier} size="sm" />
                      </div>
                      <ArrowRight size={18} className="whatif-arrow" />
                      <div className="whatif-col">
                        <span className="detail-label">Adjusted</span>
                        <span className="whatif-prob num" style={{ color: TIER_COLORS[sim.adjusted.risk_tier] }}>
                          {fmtNum(sim.adjusted.delay_probability_pct, 1)}%
                        </span>
                        <RiskPill tier={sim.adjusted.risk_tier} size="sm" />
                      </div>
                    </div>
                    <div className="mitigation-summary">
                      <div className={`delta-chip ${sim.delta.risk_delta_pp <= 0 ? "is-good" : "is-bad"}`}>
                        <span className="delta-value num">{fmtSigned(sim.delta.risk_delta_pp, 1)} pp</span>
                        <span className="delta-label">Δ Risk</span>
                      </div>
                      <div className={`delta-chip ${sim.delta.p50_delta_days <= 0 ? "is-good" : "is-bad"}`}>
                        <span className="delta-value num">{fmtSigned(sim.delta.p50_delta_days, 1)} d</span>
                        <span className="delta-label">Δ P50 days</span>
                      </div>
                      <div className="delta-chip">
                        <span className="delta-value num">{fmtDate(sim.adjusted.forecast_completion_date ?? sim.adjusted.predicted_completion_date)}</span>
                        <span className="delta-label">New finish date · was {fmtDate(sim.baseline.forecast_completion_date ?? sim.baseline.predicted_completion_date)}</span>
                      </div>
                    </div>
                    <div className="whatif-foot">
                      <span>
                        Tier <strong>{sim.delta.tier_before} → {sim.delta.tier_after}</strong>
                      </span>
                      <span>
                        P90 change <strong className="num">{fmtSigned(sim.delta.p90_delta_days, 1)} d</strong>
                      </span>
                      <span>
                        Risk change <strong className="num">{fmtSigned(sim.delta.risk_delta_pct, 0)}%</strong>
                      </span>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm whatif-save"
                        onClick={saveScenario}
                        disabled={savingScenario || simming}
                      >
                        {savingScenario ? <LoaderCircle size={14} className="spin" /> : <BookmarkPlus size={14} />}
                        {sim.scenario_id ? "Scenario saved" : "Save scenario"}
                      </button>
                    </div>
                  </div>
                )}
              </>
            )}
          </Card>

          <div className="save-row">
            <button type="button" className="btn btn-primary" onClick={saveSite} disabled={savingSite || !prediction || predicting || savedProjectId !== null}>
              {savingSite ? <LoaderCircle size={16} className="spin" /> : savedProjectId ? <Check size={16} /> : <BookmarkPlus size={16} />}
              {savedProjectId ? "Saved to Portfolio" : "Save to Portfolio"}
            </button>
            <span className="save-hint">Stores input + forecast in SQLite · updates tracked sites on Overview</span>
            {toast && (
              <span className={`toast ${toast.kind === "ok" ? "toast-ok" : "toast-err"}`}>
                {toast.kind === "ok" && <Check size={14} />}
                {toast.text}
              </span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
