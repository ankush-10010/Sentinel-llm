import http from 'k6/http';
import { check, sleep } from 'k6';
import { Rate, Trend } from 'k6/metrics';

const errorRate = new Rate('error_rate');
const apiLatency = new Trend('api_latency_ms');

export const options = {
  stages: [
    { duration: '30s', target: 50 },
    { duration: '30s', target: 150 },
    { duration: '30s', target: 300 },
    { duration: '30s', target: 500 },
    { duration: '30s', target: 800 },
    { duration: '30s', target: 1000 },
    { duration: '20s', target: 0 },
  ],
  thresholds: {
    http_req_duration: ['p(95)<200'],
    error_rate: ['rate<0.01'],
  },
};

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';
const MOCK_URL = __ENV.MOCK_URL || '';

export default function () {
  const r = Math.random();
  let res;

  if (MOCK_URL && r < 0.25) {
    res = http.post(
      `${MOCK_URL}/v1/chat/completions`,
      JSON.stringify({
        tenant_id: 'tenant-acme',
        model_name: 'gpt-4o-mini',
        prompt: 'Summarize active p1 alerts.',
        max_tokens: 128,
      }),
      { headers: { 'Content-Type': 'application/json' } }
    );
  } else if (r < 0.5) {
    res = http.get(`${BASE_URL}/api/v1/anomalies/?limit=20`);
  } else if (r < 0.7) {
    res = http.get(`${BASE_URL}/api/v1/guardrails/?limit=20`);
  } else if (r < 0.85) {
    res = http.get(`${BASE_URL}/api/v1/incidents/?limit=20`);
  } else if (r < 0.95) {
    res = http.get(`${BASE_URL}/api/v1/healing/status`);
  } else {
    res = http.get(`${BASE_URL}/health`);
  }

  apiLatency.add(res.timings.duration);
  const ok = check(res, { 'status 200': (resp) => resp.status === 200 });
  errorRate.add(!ok);
  sleep(0.05);
}
