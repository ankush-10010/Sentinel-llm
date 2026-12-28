import { useCallback, useEffect, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api';

export default function ABTestPage() {
  const [results, setResults] = useState([]);
  const [timeline, setTimeline] = useState([]);
  const [bucketMinutes, setBucketMinutes] = useState(2);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    try {
      const [resData, tlData] = await Promise.all([
        api.getABResults(),
        api.getABTimeline(bucketMinutes),
      ]);
      setResults(resData);
      const byBucket = {};
      tlData.forEach((row) => {
        const key = new Date(row.bucket).toLocaleTimeString();
        if (!byBucket[key]) byBucket[key] = { bucket: key };
        byBucket[key][row.model_version] = Number(((row.anomaly_rate || 0) * 100).toFixed(2));
      });
      setTimeline(Object.values(byBucket));
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, [bucketMinutes]);

  useEffect(() => {
    const initial = window.setTimeout(load, 0);
    const id = window.setInterval(load, 8000);
    return () => {
      window.clearTimeout(initial);
      window.clearInterval(id);
    };
  }, [load]);

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>A/B Model Comparison</h1>
          <p className="muted">Deterministic CRC32 split: isolation_forest_v1 vs ewma_mad_v1 (or lstm_v1)</p>
        </div>
        <div className="filter-bar">
          <select
            className="input"
            value={bucketMinutes}
            onChange={(e) => setBucketMinutes(Number(e.target.value))}
          >
            <option value={1}>1m buckets</option>
            <option value={2}>2m buckets</option>
            <option value={5}>5m buckets</option>
            <option value={15}>15m buckets</option>
            <option value={60}>60m buckets</option>
          </select>
          <button className="btn" onClick={load}>Refresh</button>
        </div>
      </div>

      {error && <div className="banner banner-red">{error}</div>}

      <div className="kpi-grid">
        {results.map((r) => (
          <div key={r.model_version} className="kpi-card">
            <span className="kpi-label mono">{r.model_version}</span>
            <span className="kpi-value">{r.total_events}</span>
            <span className="kpi-sub">
              {r.anomalies_detected} flagged · avg score {Number(r.avg_score || 0).toFixed(4)}
            </span>
            <span className="kpi-sub">
              p95 latency {Number(r.p95_latency_ms || 0).toFixed(2)} ms
            </span>
          </div>
        ))}
      </div>

      <section className="panel">
        <h2>Anomaly Rate Over Time (%)</h2>
        <div style={{ width: '100%', height: 300 }}>
          <ResponsiveContainer>
            <LineChart data={timeline}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
              <XAxis dataKey="bucket" stroke="#94a3b8" tick={{ fontSize: 11 }} />
              <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} unit="%" />
              <Tooltip
                contentStyle={{ background: '#111827', border: '1px solid rgba(255,255,255,0.12)' }}
              />
              <Legend />
              <Line
                type="monotone"
                dataKey="isolation_forest_v1"
                stroke="#ef4444"
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="lstm_v1"
                stroke="#3b82f6"
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="ewma_mad_v1"
                stroke="#10b981"
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  );
}
