import http from 'k6/http';
import { check } from 'k6';
import { Rate } from 'k6/metrics';

const errorRate = new Rate('error_rate');
const TARGET_RPS = Number(__ENV.TARGET_RPS || 150);
const DURATION = __ENV.DURATION || '2m';

export const options = {
  scenarios: {
    constant_load: {
      executor: 'constant-arrival-rate',
      rate: TARGET_RPS,
      timeUnit: '1s',
      duration: DURATION,
      preAllocatedVUs: Math.max(50, Math.ceil(TARGET_RPS / 2)),
      maxVUs: Math.max(200, TARGET_RPS * 2),
    },
  },
  thresholds: {
    http_req_duration: ['p(95)<200'],
    error_rate: ['rate<0.01'],
  },
};

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';

export default function () {
  const endpoints = [
    '/api/v1/anomalies/?limit=20',
    '/api/v1/guardrails/stats',
    '/api/v1/incidents/stats',
    '/api/v1/ab-test/results',
    '/api/v1/services/',
  ];
  const path = endpoints[Math.floor(Math.random() * endpoints.length)];
  const res = http.get(`${BASE_URL}${path}`);
  const ok = check(res, { 'status 200': (r) => r.status === 200 });
  errorRate.add(!ok);
}
