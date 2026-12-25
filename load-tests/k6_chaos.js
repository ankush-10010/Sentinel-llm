import http from 'k6/http';
import { check, sleep } from 'k6';
import { Rate } from 'k6/metrics';

const serverErrorRate = new Rate('server_5xx_rate');

export const options = {
  stages: [
    { duration: '20s', target: 30 },
    { duration: '40s', target: 120 },
    { duration: '20s', target: 0 },
  ],
  thresholds: {
    server_5xx_rate: ['rate<0.01'],
  },
};

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';

export default function () {
  const r = Math.random();
  let res;

  if (r < 0.2) {
    // Expect clean 404 on unknown incident IDs — never a 500 crash
    res = http.get(`${BASE_URL}/api/v1/incidents/99999999`);
    check(res, { 'missing incident returns 404': (resp) => resp.status === 404 });
  } else if (r < 0.35) {
    // Expect clean 422 validation error on invalid bucket_minutes=0
    res = http.get(`${BASE_URL}/api/v1/ab-test/timeline?bucket_minutes=0`);
    check(res, { 'invalid bucket rejected 422': (resp) => resp.status === 422 });
  } else if (r < 0.5) {
    // Expect clean 422 on invalid healing mode
    res = http.post(
      `${BASE_URL}/api/v1/healing/mode`,
      JSON.stringify({ mode: 'invalid_mode' }),
      { headers: { 'Content-Type': 'application/json' } }
    );
    check(res, { 'invalid mode rejected 422': (resp) => resp.status === 422 });
  } else if (r < 0.75) {
    res = http.get(`${BASE_URL}/api/v1/anomalies/?limit=50`);
    check(res, { 'anomalies ok': (resp) => resp.status === 200 });
  } else {
    res = http.get(`${BASE_URL}/health`);
    check(res, { 'health ok': (resp) => resp.status === 200 });
  }

  serverErrorRate.add(res.status >= 500);
  sleep(0.05);
}
