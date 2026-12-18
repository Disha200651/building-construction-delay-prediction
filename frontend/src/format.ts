import type { RiskTier } from "./types";

export const PHASES = ["Foundation", "Structure", "Envelope", "MEP", "Finishing"];
export const PROJECT_TYPES = ["Residential", "Commercial", "Industrial", "Infrastructure", "Institutional"];
export const REGIONS = [
  "Mumbai",
  "Delhi NCR",
  "Bengaluru",
  "Chennai",
  "Hyderabad",
  "Kolkata",
  "Ahmedabad",
  "Pune",
];

export const TIER_COLORS: Record<RiskTier, string> = {
  Low: "#2E7D32",
  Medium: "#C86428",
  High: "#B42318",
};

export const TIER_SOFT: Record<RiskTier, string> = {
  Low: "rgba(46, 125, 50, 0.14)",
  Medium: "rgba(200, 100, 40, 0.16)",
  High: "rgba(180, 35, 24, 0.14)",
};

export const CHART = {
  green: "#1B5E4A",
  greenSoft: "rgba(27, 94, 74, 0.12)",
  terracotta: "#C86428",
  terracottaSoft: "rgba(200, 100, 40, 0.16)",
  brick: "#B42318",
  safe: "#2E7D32",
  ink: "#1E1E1B",
  muted: "#64635E",
  line: "#E6E2DA",
  grid: "#ECE8E0",
  neutral: "#9A9488",
  neutralLight: "#D9D3C7",
  surface: "#FFFFFF",
  page: "#F8F7F4",
};

export const AXIS_TICK = { fontSize: 11, fill: "#64635E" };

export function tooltipStyle() {
  return {
    contentStyle: {
      background: "#FFFFFF",
      border: "1px solid #E6E2DA",
      borderRadius: 10,
      boxShadow: "0 10px 30px -12px rgba(30, 30, 27, 0.25)",
      fontSize: 12,
      color: "#1E1E1B",
      padding: "8px 10px",
    },
    labelStyle: { color: "#64635E", fontSize: 11, marginBottom: 4, fontWeight: 600 },
    itemStyle: { padding: 0 },
    cursor: { fill: "rgba(27, 94, 74, 0.05)" },
  };
}

export function fmtNum(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return v.toLocaleString("en-IN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export function fmtInt(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Math.round(v).toLocaleString("en-IN");
}

export function fmtSigned(v: number, digits = 1): string {
  const sign = v > 0 ? "+" : v < 0 ? "−" : "";
  return `${sign}${fmtNum(Math.abs(v), digits)}`;
}

/** Indian rupees in short form: crore (Cr) and lakh (L). */
export function fmtMoney(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  const sign = v < 0 ? "−" : "";
  if (abs >= 1e7) return `${sign}₹${fmtNum(abs / 1e7, 2)} Cr`;
  if (abs >= 1e5) return `${sign}₹${fmtNum(abs / 1e5, 1)} L`;
  return `${sign}₹${Math.round(abs).toLocaleString("en-IN")}`;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function toDate(iso?: string | null): Date | null {
  if (!iso) return null;
  const text = iso.length <= 10 ? `${iso}T00:00:00` : iso;
  const d = new Date(text);
  return Number.isNaN(d.getTime()) ? null : d;
}

export function fmtDate(iso?: string | null): string {
  const d = toDate(iso);
  if (!d) return "—";
  return `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}`;
}

export function fmtMonthYear(iso: string): string {
  const d = toDate(iso);
  if (!d) return "";
  return `${MONTHS[d.getMonth()]} ${String(d.getFullYear()).slice(2)}`;
}

export function fmtDateTime(iso?: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}, ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

/** UTC day number for a date-only ISO string (no DST drift). */
export function dayNumber(iso: string): number {
  const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
  return Math.floor(Date.UTC(y, (m || 1) - 1, d || 1) / 86_400_000);
}

export function todayISO(): string {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, "0");
  const d = String(now.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

export function riskTone(tier: RiskTier): "ok" | "warn" | "critical" {
  if (tier === "Low") return "ok";
  if (tier === "Medium") return "warn";
  return "critical";
}

