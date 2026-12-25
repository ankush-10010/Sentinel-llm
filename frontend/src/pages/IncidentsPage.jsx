import { useCallback, useEffect, useState } from 'react';
import { api } from '../api';

export default function IncidentsPage() {
  const [rows, setRows] = useState([]);
  const [severity, setSeverity] = useState('');
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    try {
      const data = await api.listIncidents({ limit: 100, severity, status });
      setRows(data);
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, [severity, status]);

  useEffect(() => {
    const initial = window.setTimeout(load, 0);
    return () => window.clearTimeout(initial);
  }, [load]);

  const act = async (fn, id) => {
    try {
      await fn(id);
      await load();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Correlated Incidents</h1>
          <p className="muted">Deduplicated metric + guardrail incidents over ±30s sliding windows</p>
        </div>
        <div className="filter-bar">
          <select className="input" value={severity} onChange={(e) => setSeverity(e.target.value)}>
            <option value="">All severities</option>
            <option value="P1">P1</option>
            <option value="P2">P2</option>
            <option value="P3">P3</option>
          </select>
          <select className="input" value={status} onChange={(e) => setStatus(e.target.value)}>
            <option value="">All statuses</option>
            <option value="open">open</option>
            <option value="acknowledged">acknowledged</option>
            <option value="resolved">resolved</option>
          </select>
          <button className="btn" onClick={load}>Refresh</button>
        </div>
      </div>

      {error && <div className="banner banner-red">{error}</div>}

      <div className="stack">
        {rows.map((inc) => (
          <div key={inc.id} className={`panel incident-card ${inc.severity === 'P1' ? 'border-red' : 'border-amber'}`}>
            <div className="row-between">
              <div className="btn-row">
                <span className={`pill ${inc.severity === 'P1' ? 'pill-red' : 'pill-amber'}`}>
                  {inc.severity}
                </span>
                <span className="pill">{inc.incident_kind}</span>
                <span className="pill pill-green">{inc.status}</span>
                <span className="mono">{inc.service_id}</span>
                {inc.trace_id && <span className="mono muted">trace={inc.trace_id}</span>}
              </div>
              <span className="mono muted">
                {inc.event_count} events · peak {Number(inc.peak_score).toFixed(2)}
              </span>
            </div>
            <p className="incident-summary">{inc.summary}</p>
            <div className="row-between">
              <span className="muted mono">
                {new Date(inc.first_seen).toLocaleTimeString()} → {new Date(inc.last_seen).toLocaleTimeString()}
              </span>
              <div className="btn-row">
                {inc.status === 'open' && (
                  <button
                    className="btn btn-sm"
                    onClick={() => act(api.acknowledgeIncident, inc.id)}
                  >
                    Acknowledge
                  </button>
                )}
                {inc.status !== 'resolved' && (
                  <button
                    className="btn btn-sm btn-primary"
                    onClick={() => act(api.resolveIncident, inc.id)}
                  >
                    Resolve
                  </button>
                )}
              </div>
            </div>
          </div>
        ))}
        {rows.length === 0 && (
          <div className="panel muted">No incidents matching your filters.</div>
        )}
      </div>
    </div>
  );
}
