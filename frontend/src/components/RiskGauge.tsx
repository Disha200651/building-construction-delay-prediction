import type { RiskTier } from "../types";
import { TIER_COLORS, fmtNum } from "../format";

export default function RiskGauge({ probabilityPct, tier }: { probabilityPct: number; tier: RiskTier }) {
  const pct = Math.max(0, Math.min(100, probabilityPct));
  const color = TIER_COLORS[tier];

  const point = (p: number, r: number): [number, number] => {
    const a = Math.PI * (1 - p / 100);
    return [100 + r * Math.cos(a), 100 - r * Math.sin(a)];
  };
  const [t1x, t1y] = point(35, 66);
  const [t1x2, t1y2] = point(35, 95);
  const [t2x, t2y] = point(65, 66);
  const [t2x2, t2y2] = point(65, 95);

  return (
    <div className="gauge-wrap" role="img" aria-label={`Delay risk ${Math.round(pct)} percent, ${tier} tier`}>
      <svg viewBox="0 0 200 112" className="gauge-svg">
        <path d="M 20 100 A 80 80 0 0 1 180 100" className="gauge-track" pathLength={100} />
        <path
          d="M 20 100 A 80 80 0 0 1 180 100"
          className="gauge-value"
          pathLength={100}
          stroke={color}
          strokeDasharray={`${Math.max(pct, 0.6)} 100`}
        />
        <line x1={t1x} y1={t1y} x2={t1x2} y2={t1y2} stroke="#FFFFFF" strokeWidth={2.6} />
        <line x1={t2x} y1={t2y} x2={t2x2} y2={t2y2} stroke="#FFFFFF" strokeWidth={2.6} />
      </svg>
      <div className="gauge-center">
        <div className="gauge-number" style={{ color }}>
          {fmtNum(pct, 0)}
          <span className="gauge-unit">%</span>
        </div>
        <div className="gauge-caption">delay risk</div>
      </div>
      <div className="gauge-scale">
        <span>Low</span>
        <span>High</span>
      </div>
    </div>
  );
}
