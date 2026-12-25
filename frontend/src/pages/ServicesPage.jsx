import { useCallback, useEffect, useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api';

export default function ServicesPage() {
  const [services, setServices] = useState([]);
  const [selected, setSelected] = useState('');
  const [series, setSeries] = useState([]);
  const [error, setError] = useState('');

  const loadServices = useCallback(async () => {
    try {
      const data = await api.listServices();
      setServices(data);
      if (!selected && data.length > 0) setSelected(data[0].id);
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, [selected]);

  const loadMetrics = useCallback(async (serviceId) => {
    if (!serviceId) return;
    try {
      const rows = await api.getMetrics(serviceId, 90);
      setSeries(
        rows.map((r) => ({
          time: new Date(r.timestamp).toLocaleTimeString(),
          cpu: Number((r.cpu_percent || 0).toFixed(2)),
          mem_mb: Number((r.memory_mb || 0).toFixed(2)),
        }))
      );
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    const initial = window.setTimeout(loadServices, 0);
    return () => window.clearTimeout(initial);
  }, [loadServices]);

  useEffect(() => {
    const initial = window.setTimeout(() => loadMetrics(selected), 0);
    const id = window.setInterval(() => loadMetrics(selected), 5000);
    return () => {
      window.clearTimeout(initial);
      window.clearInterval(id);
    };
  }, [selected, loadMetrics]);

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Services</h1>
          <p className="muted">Monitored microservices and rolling CPU / Memory telemetry</p>
        </div>
        <button className="btn" onClick={loadServices}>Refresh</button>
      </div>

      {error && <div className="banner banner-red">{error}</div>}

      <section className="panel">
        <table className="data-table">
          <thead>
            <tr>
              <th>Service ID</th>
              <th>First Seen</th>
              <th>Last Seen</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {services.map((svc) => (
              <tr key={svc.id} className={svc.id === selected ? 'row-selected' : ''}>
                <td className="mono">{svc.id}</td>
                <td>{new Date(svc.first_seen).toLocaleString()}</td>
                <td>{new Date(svc.last_seen).toLocaleString()}</td>
                <td>
                  <button className="btn btn-sm" onClick={() => setSelected(svc.id)}>
                    Inspect
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      {selected && (
        <section className="panel">
          <div className="panel-header">
            <h2>Telemetry — <span className="mono">{selected}</span></h2>
          </div>
          <div style={{ width: '100%', height: 280 }}>
            <ResponsiveContainer>
              <LineChart data={series}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                <XAxis dataKey="time" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ background: '#111827', border: '1px solid rgba(255,255,255,0.12)' }}
                />
                <Line type="monotone" dataKey="cpu" stroke="#ef4444" dot={false} name="CPU %" />
                <Line type="monotone" dataKey="mem_mb" stroke="#3b82f6" dot={false} name="Memory MB" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}
    </div>
  );
}
