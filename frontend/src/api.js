const API_BASE = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '');
const WS_BASE = (import.meta.env.VITE_WS_URL || 'ws://localhost:8000').replace(/\/$/, '');

export const WS_LIVE_FEED_URL = `${WS_BASE}/ws/live-feed`;

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`${res.status} ${res.statusText}: ${body}`);
  }
  return res.json();
}

export function buildQuery(params) {
  const qs = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== '') qs.set(k, String(v));
  });
  const encoded = qs.toString();
  return encoded ? `?${encoded}` : '';
}

export const api = {
  getHealth: () => request('/health'),
  listServices: () => request('/api/v1/services/'),
  getMetrics: (serviceId, limit = 120) =>
    request(`/api/v1/metrics/${encodeURIComponent(serviceId)}${buildQuery({ limit })}`),
  getLatestMetrics: () => request('/api/v1/metrics/'),

  listAnomalies: (params = {}) => request(`/api/v1/anomalies/${buildQuery(params)}`),
  acknowledgeAnomaly: (id) => request(`/api/v1/anomalies/${id}/acknowledge`, { method: 'POST' }),

  listGuardrails: (params = {}) => request(`/api/v1/guardrails/${buildQuery(params)}`),
  getGuardrailStats: () => request('/api/v1/guardrails/stats'),
  acknowledgeGuardrail: (id) => request(`/api/v1/guardrails/${id}/acknowledge`, { method: 'POST' }),

  listIncidents: (params = {}) => request(`/api/v1/incidents/${buildQuery(params)}`),
  getIncidentStats: () => request('/api/v1/incidents/stats'),
  acknowledgeIncident: (id) => request(`/api/v1/incidents/${id}/acknowledge`, { method: 'POST' }),
  resolveIncident: (id) => request(`/api/v1/incidents/${id}/resolve`, { method: 'POST' }),

  listHealingActions: (params = {}) => request(`/api/v1/healing/actions${buildQuery(params)}`),
  getHealingStatus: () => request('/api/v1/healing/status'),
  setHealingMode: (mode) =>
    request('/api/v1/healing/mode', { method: 'POST', body: JSON.stringify({ mode }) }),
  resetCircuitBreaker: () =>
    request('/api/v1/healing/circuit-breaker/reset', { method: 'POST' }),
  rollbackHealingAction: (id) =>
    request(`/api/v1/healing/actions/${id}/rollback`, { method: 'POST' }),

  getABResults: () => request('/api/v1/ab-test/results'),
  getABTimeline: (bucketMinutes = 5) =>
    request(`/api/v1/ab-test/timeline${buildQuery({ bucket_minutes: bucketMinutes })}`),

  listLogs: (params = {}) => request(`/api/v1/logs/${buildQuery(params)}`),

  listFeedback: (params = {}) => request(`/api/v1/feedback/${buildQuery(params)}`),
  submitFeedback: (payload) =>
    request('/api/v1/feedback/', { method: 'POST', body: JSON.stringify(payload) }),
};

export function eventKey(evt) {
  return `${evt.channel || evt.event_type || 'evt'}:${evt.id ?? 'na'}:${evt.timestamp || ''}`;
}
