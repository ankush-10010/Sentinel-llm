import { useCallback, useEffect, useState } from 'react';
import { api } from '../api';

export default function AnomaliesPage() {
  const [rows, setRows] = useState([]);
  const [serviceFilter, setServiceFilter] = useState('');
  const [unackedOnly, setUnackedOnly] = useState(false);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    try {
      const data = await api.listAnomalies({
        limit: 100,
        service_id: serviceFilter.trim(),
        unacked_only: unackedOnly ? 'true' : '',
      });
      setRows(data);
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, [serviceFilter, unackedOnly]);

  useEffect(() => {
    const initial = window.setTimeout(load, 0);
    return () => window.clearTimeout(initial);
  }, [load]);

  const handleAck = async (id) => {
    try {
      await api.acknowledgeAnomaly(id);
      await load();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Metric Anomalies</h1>
          <p className="muted">Scores from threshold_v1, isolation_forest_v1, and lstm_v1</p>
        </div>
        <div className="filter-bar">
          <input
            className="input"
            placeholder="Filter service_id..."
            value={serviceFilter}
            onChange={(e) => setServiceFilter(e.target.value)}
          />
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={unackedOnly}
              onChange={(e) => setUnackedOnly(e.target.checked)}
            />
            Unacked only
          </label>
          <button className="btn" onClick={load}>Refresh</button>
        </div>
      </div>

      {error && <div className="banner banner-red">{error}</div>}

      <section className="panel">
        <table className="data-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Service</th>
              <th>Model</th>
              <th>Score</th>
              <th>Time</th>
              <th>Details</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id}>
                <td className="mono">{r.id}</td>
                <td className="mono">{r.service_id}</td>
                <td><span className="pill">{r.model_version}</span></td>
                <td className={r.anomaly_score >= 0.85 ? 'value-red' : 'value-amber'}>
                  {Number(r.anomaly_score).toFixed(3)}
                </td>
                <td>{new Date(r.timestamp).toLocaleTimeString()}</td>
                <td className="mono small-cell">
                  {typeof r.details === 'string' ? r.details : JSON.stringify(r.details)}
                </td>
                <td>
                  {r.acknowledged ? (
                    <span className="pill pill-green">Acked</span>
                  ) : (
                    <button className="btn btn-sm" onClick={() => handleAck(r.id)}>
                      Acknowledge
                    </button>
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
