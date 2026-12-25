import { useCallback, useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, eventKey } from '../api';

export default function DashboardPage({ events, onClearEvents }) {
  const [summary, setSummary] = useState({
    services: 0,
    openIncidents: 0,
    p1Incidents: 0,
    guardrails: 0,
    healing: null,
  });
  const [guardrailChart, setGuardrailChart] = useState([]);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    try {
      const [services, incidents, gStats, healing] = await Promise.all([
        api.listServices(),
        api.listIncidents({ limit: 100 }),
        api.getGuardrailStats(),
        api.getHealingStatus(),
      ]);
      const open = incidents.filter((i) => i.status === 'open');
      const byLabel = {};
      gStats.forEach((row) => {
        byLabel[row.label] = (byLabel[row.label] || 0) + Number(row.total_events || 0);
      });
      setSummary({
        services: services.length,
        openIncidents: open.length,
        p1Incidents: open.filter((i) => i.severity === 'P1').length,
        guardrails: gStats.reduce((acc, r) => acc + Number(r.total_events || 0), 0),
        healing,
      });
      setGuardrailChart(
        Object.entries(byLabel).map(([label, count]) => ({ label, count }))
      );
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    const initial = window.setTimeout(load, 0);
    const id = window.setInterval(load, 8000);
    return () => {
      window.clearTimeout(initial);
      window.clearInterval(id);
    };
  }, [load]);

  const copyJson = (evt) => {
    navigator.clipboard.writeText(JSON.stringify(evt, null, 2));
  };

  const downloadJson = (evt) => {
    const uri = `data:text/json;charset=utf-8,${encodeURIComponent(JSON.stringify(evt, null, 2))}`;
    const anchor = document.createElement('a');
    anchor.href = uri;
    anchor.download = `${evt.event_type || 'event'}_${evt.service_id || 'svc'}_${Date.now()}.json`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  };

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Overview Dashboard</h1>
          <p className="muted">Real-time LLM observability, guardrails, correlation, and self-healing</p>
        </div>
        <button className="btn" onClick={load}>Refresh</button>
      </div>

      {error && <div className="banner banner-red">{error}</div>}

      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Active Services</span>
          <span className="kpi-value">{summary.services}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Open Incidents</span>
          <span className="kpi-value value-red">{summary.openIncidents}</span>
          <span className="kpi-sub">{summary.p1Incidents} critical (P1)</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Guardrails (24h)</span>
          <span className="kpi-value value-amber">{summary.guardrails}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Self-Healing</span>
          <span className="kpi-value">
            {(summary.healing?.mode || 'shadow').toUpperCase()}
          </span>
          <span className="kpi-sub">
            {summary.healing?.circuit_breaker_open ? 'Circuit Breaker OPEN' : 'Breaker healthy'}
          </span>
        </div>
      </div>

      <section className="panel">
        <div className="panel-header">
          <h2>Guardrail Detections by Class (24h)</h2>
        </div>
        {guardrailChart.length === 0 ? (
          <p className="muted">No guardrail detections in the last 24 hours yet.</p>
        ) : (
          <div style={{ width: '100%', height: 240 }}>
            <ResponsiveContainer>
              <BarChart data={guardrailChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                <XAxis dataKey="label" stroke="#94a3b8" tick={{ fontSize: 12 }} />
                <YAxis stroke="#94a3b8" tick={{ fontSize: 12 }} />
                <Tooltip
                  contentStyle={{ background: '#111827', border: '1px solid rgba(255,255,255,0.12)' }}
                />
                <Bar dataKey="count" fill="#3b82f6" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2>Live Redis Pub/Sub Feed ({events.length})</h2>
          {events.length > 0 && (
            <button className="btn btn-sm" onClick={onClearEvents}>Clear</button>
          )}
        </div>
        {events.length === 0 ? (
          <p className="muted">Waiting for live events on sentinel:anomalies, guardrails, incidents, healing...</p>
        ) : (
          <div className="card-grid">
            {events.slice(0, 12).map((evt) => (
              <div
                key={eventKey(evt)}
                className={`event-card ${evt.event_type === 'incident' ? 'border-red' : evt.event_type === 'healing' ? 'border-purple' : evt.event_type === 'guardrail' ? 'border-amber' : ''}`}
              >
                <div className="row-between">
                  <span className="pill">{evt.event_type || evt.channel}</span>
                  <span className="mono muted">
                    {evt.timestamp ? new Date(evt.timestamp).toLocaleTimeString() : ''}
                  </span>
                </div>
                <div className="svc-title">{evt.service_id}</div>
                {evt.summary && <p className="card-summary">{evt.summary}</p>}
                <div className="meta-row">
                  <span>Score: {evt.anomaly_score !== undefined ? Number(evt.anomaly_score).toFixed(3) : 'N/A'}</span>
                  <span className="mono muted">{evt.model_version}</span>
                </div>
                <div className="btn-row">
                  <button className="btn btn-sm" onClick={() => copyJson(evt)}>Copy JSON</button>
                  <button className="btn btn-sm" onClick={() => downloadJson(evt)}>Download</button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
