import { useCallback, useEffect, useState } from 'react';
import { api } from '../api';

const LABELS = [
  '',
  'prompt_injection',
  'pii_leak',
  'toxicity',
  'agent_loop_error',
  'provider_timeout',
];

export default function GuardrailsPage() {
  const [rows, setRows] = useState([]);
  const [stats, setStats] = useState([]);
  const [fpIds, setFpIds] = useState(new Set());
  const [labelFilter, setLabelFilter] = useState('');
  const [unackedOnly, setUnackedOnly] = useState(false);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    try {
      const [listData, statsData, fbData] = await Promise.all([
        api.listGuardrails({
          limit: 100,
          label: labelFilter,
          unacked_only: unackedOnly ? 'true' : '',
        }),
        api.getGuardrailStats(),
        api.listFeedback({ event_type: 'guardrail', limit: 500 }).catch(() => []),
      ]);
      setRows(listData);
      setStats(statsData);
      setFpIds(new Set(fbData.filter((f) => f.is_false_positive).map((f) => f.event_id)));
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, [labelFilter, unackedOnly]);

  useEffect(() => {
    const initial = window.setTimeout(load, 0);
    return () => window.clearTimeout(initial);
  }, [load]);

  const handleAck = async (id) => {
    try {
      await api.acknowledgeGuardrail(id);
      await load();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleToggleFP = async (row) => {
    const nextValue = !fpIds.has(row.id);
    try {
      await api.submitFeedback({
        event_type: 'guardrail',
        event_id: row.id,
        service_id: row.service_id,
        predicted_label: row.label,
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
          <h1>LLM Guardrails</h1>
          <p className="muted">Two-stage cascade: regex prefilter_v1 + distilbert_guardrail_int8</p>
        </div>
        <div className="filter-bar">
          <select
            className="input"
            value={labelFilter}
            onChange={(e) => setLabelFilter(e.target.value)}
          >
            {LABELS.map((lbl) => (
              <option key={lbl || 'all'} value={lbl}>
                {lbl || 'All classes'}
              </option>
            ))}
          </select>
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

      <div className="kpi-grid">
        {stats.map((s) => (
          <div key={`${s.label}:${s.stage}`} className="kpi-card">
            <span className="kpi-label">{s.label}</span>
            <span className="kpi-value">{s.total_events}</span>
            <span className="kpi-sub">
              {s.stage} · avg {Number(s.avg_confidence).toFixed(3)}
            </span>
          </div>
        ))}
      </div>

      <section className="panel">
        <table className="data-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Class</th>
              <th>Stage</th>
              <th>Conf</th>
              <th>Service</th>
              <th>Excerpt</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id}>
                <td className="mono">{r.id}</td>
                <td><span className="pill pill-amber">{r.label}</span></td>
                <td><span className="pill">{r.stage}</span></td>
                <td>{Number(r.confidence).toFixed(3)}</td>
                <td className="mono">{r.service_id}</td>
                <td className="small-cell">{r.log_excerpt}</td>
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
