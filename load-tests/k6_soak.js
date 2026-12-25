import http from 'k6/http';
import { check, sleep } from 'k6';
import { Rate } from 'k6/metrics';

const errorRate = new Rate('error_rate');
const SOAK_DURATION = __ENV.SOAK_DURATION || '60m';
const SOAK_VUS = Number(__ENV.SOAK_VUS || 40);

export const options = {
  stages: [
    { duration: '1m', target: SOAK_VUS },
    { duration: SOAK_DURATION, target: SOAK_VUS },
    { duration: '30s', target: 0 },
  ],
  thresholds: {
    http_req_duration: ['p(95)<250'],
    error_rate: ['rate<0.005'],
  },
};

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';

export default function () {
  const r = Math.random();
  let res;

  if (r < 0.3) {
    res = http.get(`${BASE_URL}/api/v1/anomalies/?limit=25`);
  } else if (r < 0.55) {
    res = http.get(`${BASE_URL}/api/v1/guardrails/?limit=25`);
  } else if (r < 0.75) {
    res = http.get(`${BASE_URL}/api/v1/incidents/?limit=25`);
  } else if (r < 0.9) {
    res = http.get(`${BASE_URL}/api/v1/logs/?limit=25`);
  } else {
    res = http.get(`${BASE_URL}/api/v1/healing/status`);
  }

  const ok = check(res, { 'status 200': (resp) => resp.status === 200 });
  errorRate.add(!ok);
  sleep(0.2);
}
