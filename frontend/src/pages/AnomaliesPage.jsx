import { useCallback, useEffect, useState } from 'react';
import { api } from '../api';

export default function AnomaliesPage() {
  const [rows, setRows] = useState([]);
  const [fpIds, setFpIds] = useState(new Set());
  const [serviceFilter, setServiceFilter] = useState('');
  const [unackedOnly, setUnackedOnly] = useState(false);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    try {
      const [data, fbData] = await Promise.all([
        api.listAnomalies({
          limit: 100,
          service_id: serviceFilter.trim(),
          unacked_only: unackedOnly ? 'true' : '',
        }),
        api.listFeedback({ event_type: 'anomaly', limit: 500 }).catch(() => []),
      ]);
      setRows(data);
      setFpIds(new Set(fbData.filter((f) => f.is_false_positive).map((f) => f.event_id)));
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

  const handleToggleFP = async (row) => {
    const nextValue = !fpIds.has(row.id);
    try {
      await api.submitFeedback({
        event_type: 'anomaly',
        event_id: row.id,
        service_id: row.service_id,
        predicted_label: row.model_version || 'metric_anomaly',
        is_false_positive: nextValue,
      });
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
          <p className="muted">Scores from threshold_v1, isolation_forest_v1, ewma_mad_v1, and lstm_v1</p>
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
                  <div className="btn-row">
                    {r.acknowledged ? (
                      <span className="pill pill-green">Acked</span>
                    ) : (
                      <button className="btn btn-sm" onClick={() => handleAck(r.id)}>
                        Acknowledge
                      </button>
                    )}
                    <button
                      className={`btn btn-sm ${fpIds.has(r.id) ? 'btn-danger' : ''}`}
                      onClick={() => handleToggleFP(r)}
                      title="Save operator label for hard-negative retraining"
                    >
                      {fpIds.has(r.id) ? 'FP Marked' : 'False Positive'}
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
