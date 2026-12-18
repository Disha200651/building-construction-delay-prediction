import { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import {
  Activity,
  BarChart3,
  ExternalLink,
  FileUp,
  LayoutDashboard,
  SlidersHorizontal,
} from "lucide-react";
import { apiGet, apiUrl } from "../api";
import type { Health } from "../types";

const NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/predict", label: "Predict & Simulate", icon: SlidersHorizontal, end: false },
  { to: "/batch", label: "Batch Scoring", icon: FileUp, end: false },
  { to: "/insights", label: "Model Insights", icon: BarChart3, end: false },
];

function LogoMark() {
  return (
    <svg viewBox="0 0 36 36" className="logo-mark" aria-hidden="true">
      <rect width="36" height="36" rx="10" fill="#1B5E4A" />
      <path
        d="M6.5 20.5h5.2l3.1-8 4.2 12.4 3.1-6.6h7.4"
        fill="none"
        stroke="#F8F7F4"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export default function Layout() {
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let alive = true;
    apiGet<Health>("/api/health")
      .then((h) => {
        if (alive) {
          setHealth(h);
          setOffline(false);
        }
      })
      .catch(() => {
        if (alive) setOffline(true);
      });
    return () => {
      alive = false;
    };
  }, []);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <LogoMark />
          <div className="brand-text">
            <span className="brand-name">SitePulse AI</span>
            <span className="brand-tag">India delay intelligence</span>
          </div>
        </div>

        <nav className="nav" aria-label="Primary">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink key={to} to={to} end={end} className={({ isActive }) => `nav-item ${isActive ? "is-active" : ""}`}>
              <Icon size={18} strokeWidth={2} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-foot">
          <div className="status-card">
            <div className="status-row">
              <span className={`status-dot ${offline ? "is-off" : health ? "is-on" : "is-wait"}`} />
              <span className="status-title">{offline ? "API offline" : health ? "Model online" : "Connecting…"}</span>
            </div>
            {health && (
              <>
                <div className="status-meta">v{health.model_version} · {health.best_models.regression.name}</div>
                <div className="status-meta status-meta-soft">Trained {health.trained_at.slice(0, 10)}</div>
              </>
            )}
            {offline && <div className="status-meta">Start the FastAPI backend on :8010</div>}
            <a className="status-link" href={apiUrl("/docs")} target="_blank" rel="noreferrer">
              <Activity size={13} /> API docs <ExternalLink size={12} />
            </a>
          </div>
        </div>
      </aside>

      <main className="main">
        <Outlet />
      </main>
    </div>
  );
}
