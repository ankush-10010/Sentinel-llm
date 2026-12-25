import { useCallback, useEffect, useState } from 'react';
import { api } from '../api';

export default function LogsPage() {
  const [rows, setRows] = useState([]);
  const [serviceId, setServiceId] = useState('');
  const [level, setLevel] = useState('');
  const [traceId, setTraceId] = useState('');
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    try {
      const data = await api.listLogs({
        limit: 150,
        service_id: serviceId.trim(),
        level,
        trace_id: traceId.trim(),
      });
      setRows(data);
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, [serviceId, level, traceId]);

  useEffect(() => {
    const initial = window.setTimeout(load, 0);
    return () => window.clearTimeout(initial);
  }, [load]);

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Structured Logs</h1>
          <p className="muted">Persisted LLM &amp; agent gateway logs from logs_history</p>
        </div>
        <div className="filter-bar">
          <input
            className="input"
            placeholder="service_id..."
            value={serviceId}
            onChange={(e) => setServiceId(e.target.value)}
          />
          <input
            className="input"
            placeholder="trace_id..."
            value={traceId}
            onChange={(e) => setTraceId(e.target.value)}
          />
          <select className="input" value={level} onChange={(e) => setLevel(e.target.value)}>
            <option value="">All levels</option>
            <option value="INFO">INFO</option>
            <option value="WARN">WARN</option>
            <option value="ERROR">ERROR</option>
            <option value="CRITICAL">CRITICAL</option>
          </select>
          <button className="btn" onClick={load}>Refresh</button>
        </div>
      </div>

      {error && <div className="banner banner-red">{error}</div>}

      <section className="panel">
        <table className="data-table">
          <thead>
            <tr>
              <th>Time</th>
              <th>Level</th>
              <th>Service</th>
              <th>Trace</th>
              <th>Label</th>
              <th>Log Line</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id}>
                <td className="mono">{new Date(r.timestamp).toLocaleTimeString()}</td>
                <td>
                  <span className={`pill ${r.level === 'ERROR' || r.level === 'CRITICAL' ? 'pill-red' : r.level === 'WARN' ? 'pill-amber' : ''}`}>
                    {r.level}
                  </span>
                </td>
                <td className="mono">{r.service_id}</td>
                <td className="mono muted">{r.trace_id || '—'}</td>
                <td><span className="pill">{r.true_label || '—'}</span></td>
                <td className="mono small-cell">{r.log_line}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
