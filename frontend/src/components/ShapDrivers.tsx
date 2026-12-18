import type { Driver } from "../types";
import { fmtSigned } from "../format";

export default function ShapDrivers({ drivers }: { drivers: Driver[] }) {
  if (!drivers.length) return <p className="muted-note">No notable drivers for this input.</p>;
  const scale = Math.max(...drivers.map((d) => Math.abs(d.impact_days)), 1);

  return (
    <div className="shap">
      <div className="shap-head">
        <span>Driver</span>
        <span>Delay impact</span>
        <span className="num">Days</span>
        <span className="num">Risk</span>
      </div>
      {drivers.map((d) => {
        const width = Math.max(3, Math.min(100, (Math.abs(d.impact_days) / scale) * 100));
        const positive = d.impact_days >= 0;
        const tip = `${d.label}: ${fmtSigned(d.impact_days, 1)} days, ${fmtSigned(d.impact_risk_pp, 1)} risk points`;
        return (
          <div className="shap-row" key={d.feature} title={tip}>
            <span className="shap-label">{d.label}</span>
            <span className="shap-track">
              <span className="shap-mid" />
              <span
                className={`shap-bar ${positive ? "is-up" : "is-down"}`}
                style={positive ? { left: "50%", width: `${width / 2}%` } : { right: "50%", width: `${width / 2}%` }}
              />
            </span>
            <span className={`shap-num num ${positive ? "t-up" : "t-down"}`}>{fmtSigned(d.impact_days, 1)}d</span>
            <span className={`shap-num num ${d.impact_risk_pp >= 0 ? "t-up" : "t-down"}`}>
              {fmtSigned(d.impact_risk_pp, 0)}%
            </span>
          </div>
        );
      })}
      <div className="shap-legend">
        <span><i className="dot dot-up" /> Pushes delay up</span>
        <span><i className="dot dot-down" /> Pulls delay down</span>
      </div>
    </div>
  );
}
