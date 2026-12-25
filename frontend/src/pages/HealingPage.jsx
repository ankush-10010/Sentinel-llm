import { useCallback, useEffect, useState } from 'react';
import { api } from '../api';

export default function HealingPage({ onStatusChange }) {
  const [status, setStatus] = useState(null);
  const [actions, setActions] = useState([]);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    try {
      const [s, a] = await Promise.all([
        api.getHealingStatus(),
        api.listHealingActions({ limit: 100 }),
      ]);
      setStatus(s);
      setActions(a);
      if (onStatusChange) onStatusChange(s);
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, [onStatusChange]);

  useEffect(() => {
    const initial = window.setTimeout(load, 0);
    const id = window.setInterval(load, 5000);
    return () => {
      window.clearTimeout(initial);
      window.clearInterval(id);
    };
  }, [load]);

  const toggleMode = async (mode) => {
    try {
      await api.setHealingMode(mode);
      await load();
    } catch (err) {
      setError(err.message);
    }
  };

  const resetBreaker = async () => {
    try {
      await api.resetCircuitBreaker();
      await load();
    } catch (err) {
      setError(err.message);
    }
  };

  const rollback = async (id) => {
    try {
      await api.rollbackHealingAction(id);
      await load();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Closed-Loop Self-Healing</h1>
          <p className="muted">Shadow proposals, live active toggles, cooldowns, and blast-radius circuit breaker</p>
        </div>
        <button className="btn" onClick={load}>Refresh</button>
      </div>

      {error && <div className="banner banner-red">{error}</div>}

      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Execution Mode</span>
          <span className="kpi-value">{(status?.mode || 'shadow').toUpperCase()}</span>
          <div className="btn-row" style={{ marginTop: '0.75rem' }}>
            <button
              className={`btn btn-sm ${status?.mode === 'shadow' ? 'btn-primary' : ''}`}
              onClick={() => toggleMode('shadow')}
            >
              Shadow
            </button>
            <button
              className={`btn btn-sm ${status?.mode === 'active' ? 'btn-danger' : ''}`}
              onClick={() => toggleMode('active')}
            >
              Active
            </button>
          </div>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Circuit Breaker</span>
          <span className={`kpi-value ${status?.circuit_breaker_open ? 'value-red' : 'value-green'}`}>
            {status?.circuit_breaker_open ? 'OPEN' : 'CLOSED'}
          </span>
          <div style={{ marginTop: '0.75rem' }}>
            <button className="btn btn-sm" onClick={resetBreaker}>
              Reset Breaker
            </button>
          </div>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Active Mitigations</span>
          <span className="kpi-value">{status?.active_mitigations?.length || 0}</span>
          <span className="kpi-sub">
            {status?.active_mitigations?.join(', ') || 'None'}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Actions (last 5m)</span>
          <span className="kpi-value">{status?.recent_actions_5m || 0}</span>
          <span className="kpi-sub">Rate cap: 10 / 5m</span>
        </div>
      </div>

      <section className="panel">
        <h2>Remediation Audit Log</h2>
        <table className="data-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Service</th>
              <th>Action</th>
              <th>Mode</th>
              <th>Status</th>
              <th>Reason</th>
              <th>Rollback</th>
            </tr>
          </thead>
          <tbody>
            {actions.map((a) => (
              <tr key={a.id}>
                <td className="mono">{a.id}</td>
                <td className="mono">{a.service_id}</td>
                <td className="mono">{a.action}</td>
                <td>
                  <span className={`pill ${a.mode === 'active' ? 'pill-red' : 'pill-amber'}`}>
                    {a.mode}
                  </span>
                </td>
                <td><span className="pill">{a.status}</span></td>
                <td className="small-cell">{a.reason}</td>
                <td>
                  {a.executed && a.status === 'executed' ? (
                    <button className="btn btn-sm btn-danger" onClick={() => rollback(a.id)}>
                      Rollback
                    </button>
                  ) : (
                    <span className="muted">—</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
