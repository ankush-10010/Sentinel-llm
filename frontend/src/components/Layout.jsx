import { NavLink } from 'react-router-dom';

const NAV_ITEMS = [
  { to: '/dashboard', label: 'Dashboard' },
  { to: '/services', label: 'Services' },
  { to: '/anomalies', label: 'Anomalies' },
  { to: '/guardrails', label: 'Guardrails' },
  { to: '/incidents', label: 'Incidents' },
  { to: '/healing', label: 'Self-Healing' },
  { to: '/ab-test', label: 'A/B Test' },
  { to: '/logs', label: 'Logs' },
];

export default function Layout({ connected, healingMode, cbOpen, children }) {
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">S</div>
          <div>
            <div className="brand-title">SentinelAI</div>
            <div className="brand-sub">LLM Ops &amp; Guardrails</div>
          </div>
        </div>

        <nav className="nav-list">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
            >
              {item.label}
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="status-row">
            <span
              className={`dot ${connected ? 'dot-green pulse-dot' : 'dot-red'}`}
            />
            <span>{connected ? 'Live WS Active' : 'Reconnecting...'}</span>
          </div>
          <div className="status-row">
            <span className={`pill ${healingMode === 'active' ? 'pill-red' : 'pill-amber'}`}>
              HEAL: {(healingMode || 'shadow').toUpperCase()}
            </span>
            {cbOpen && <span className="pill pill-red">CB OPEN</span>}
          </div>
        </div>
      </aside>

      <main className="content">{children}</main>
    </div>
  );
}
