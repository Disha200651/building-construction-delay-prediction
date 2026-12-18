import { useEffect, useState, type ReactNode } from "react";
import { AlertTriangle, LoaderCircle, RefreshCw } from "lucide-react";
import type { RiskTier } from "../types";
import { fmtNum, riskTone } from "../format";
import type { ApiFieldError } from "../api";

/* ------------------------------------------------------------------ Card */
export function Card({
  title,
  icon,
  action,
  subtitle,
  children,
  className = "",
}: {
  title?: ReactNode;
  icon?: ReactNode;
  action?: ReactNode;
  subtitle?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`card ${className}`}>
      {(title || action) && (
        <header className="card-head">
          <div className="card-title-wrap">
            {icon && <span className="card-icon">{icon}</span>}
            <div className="card-title-text">
              {title && <h2 className="card-title">{title}</h2>}
              {subtitle && <p className="card-sub">{subtitle}</p>}
            </div>
          </div>
          {action && <div className="card-action">{action}</div>}
        </header>
      )}
      <div className="card-body">{children}</div>
    </section>
  );
}

/* ------------------------------------------------------------- Risk pill */
export function RiskPill({ tier, pct, size = "md" }: { tier: RiskTier; pct?: number; size?: "sm" | "md" }) {
  return (
    <span className={`pill pill-${riskTone(tier)} ${size === "sm" ? "pill-sm" : ""}`}>
      <span className="pill-dot" />
      {tier}
      {pct !== undefined ? ` · ${fmtNum(pct, 1)}%` : ""}
    </span>
  );
}

/* ------------------------------------------------------------ State views */
export function LoadingBlock({ label = "Loading data" }: { label?: string }) {
  return (
    <div className="state-block">
      <LoaderCircle size={22} className="spin" />
      <span>{label}</span>
    </div>
  );
}

export function ErrorBanner({
  message,
  errors,
  onRetry,
}: {
  message: string;
  errors?: ApiFieldError[];
  onRetry?: () => void;
}) {
  return (
    <div className="error-banner" role="alert">
      <AlertTriangle size={18} />
      <div className="error-text">
        <strong>{message}</strong>
        {errors && errors.length > 0 && (
          <ul>
            {errors.slice(0, 6).map((e, i) => (
              <li key={i}>
                {e.field ? <code>{e.field}</code> : null} {e.message}
              </li>
            ))}
          </ul>
        )}
      </div>
      {onRetry && (
        <button type="button" className="btn btn-secondary btn-sm" onClick={onRetry}>
          <RefreshCw size={14} /> Retry
        </button>
      )}
    </div>
  );
}

export function Toggle({
  checked,
  onChange,
  label,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
  label: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      className={`toggle ${checked ? "is-on" : ""}`}
      onClick={() => onChange(!checked)}
    >
      <span className="toggle-knob" />
    </button>
  );
}

/* ---------------------------------------------------------------- Inputs */
export function NumberField({
  label,
  value,
  onChange,
  min,
  max,
  step = 1,
  prefix,
  suffix,
  hint,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min?: number;
  max?: number;
  step?: number;
  prefix?: string;
  suffix?: string;
  hint?: string;
}) {
  const [text, setText] = useState<string>(String(value));

  useEffect(() => {
    setText((prev) => (prev !== "" && Number(prev) === value ? prev : String(value)));
  }, [value]);

  const handleChange = (raw: string) => {
    setText(raw);
    if (raw.trim() === "") return;
    const n = Number(raw);
    if (!Number.isFinite(n)) return;
    if (min !== undefined && n < min) return;
    if (max !== undefined && n > max) return;
    onChange(n);
  };

  const handleBlur = () => {
    let n = Number(text);
    if (text.trim() === "" || !Number.isFinite(n)) {
      setText(String(value));
      return;
    }
    if (min !== undefined && n < min) n = min;
    if (max !== undefined && n > max) n = max;
    setText(String(n));
    if (n !== value) onChange(n);
  };

  return (
    <label className="field">
      <span className="field-label">{label}</span>
      <span className={`input-wrap ${prefix ? "has-prefix" : ""} ${suffix ? "has-suffix" : ""}`}>
        {prefix && <span className="input-affix affix-left">{prefix}</span>}
        <input
          className="input input-number"
          type="number"
          inputMode="decimal"
          value={text}
          min={min}
          max={max}
          step={step}
          onChange={(e) => handleChange(e.target.value)}
          onBlur={handleBlur}
          onKeyDown={(e) => {
            if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          }}
        />
        {suffix && <span className="input-affix affix-right">{suffix}</span>}
      </span>
      {hint && <span className="field-hint">{hint}</span>}
    </label>
  );
}

export function SelectField({
  label,
  value,
  onChange,
  options,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  options: string[];
}) {
  const list = options.includes(value) ? options : [value, ...options];
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      <select className="input select" value={value} onChange={(e) => onChange(e.target.value)}>
        {list.map((o) => (
          <option key={o} value={o}>
            {o}
          </option>
        ))}
      </select>
    </label>
  );
}

export function SliderField({
  label,
  value,
  onChange,
  min,
  max,
  step = 1,
  unit = "",
  digits = 0,
  compact = false,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step?: number;
  unit?: string;
  digits?: number;
  compact?: boolean;
}) {
  return (
    <label className={`field slider-field ${compact ? "is-compact" : ""}`}>
      <span className="field-top">
        <span className="field-label">{label}</span>
        <span className="slider-value">
          {fmtNum(value, digits)}
          {unit}
        </span>
      </span>
      <input
        className="slider"
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  );
}
