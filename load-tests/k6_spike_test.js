import http from 'k6/http';
import { sleep, check } from 'k6';
import { Rate, Trend } from 'k6/metrics';

// Custom metrics
const errorRate = new Rate('error_rate');
const anomalyLatency = new Trend('anomaly_detection_latency');

export const options = {
  stages: [
    { duration: '30s', target: 50 },    // warm up
    { duration: '60s', target: 200 },   // sustained load
    { duration: '10s', target: 500 },   // spike — watch Kafka metrics spike in Kafdrop
    { duration: '20s', target: 0 },     // ramp down
  ],
  thresholds: {
    http_req_duration: ['p(95)<500'],   // 95th percentile under 500ms
    error_rate: ['rate<0.01'],          // less than 1% errors
  },
};

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';
const MOCK_URL = __ENV.MOCK_URL || 'http://localhost:8001';

export default function () {
  const n = Math.random();

  if (n < 0.25) {
    chatCompletionRequest();
  } else if (n < 0.45) {
    agentRunRequest();
  } else if (n < 0.75) {
    getAnomalies();
  } else if (n < 0.9) {
    healthCheck();
  } else {
    getServices();
  }

  sleep(0.1);
}

function chatCompletionRequest() {
  const tenants = ['tenant-acme', 'tenant-fin', 'tenant-dev', 'tenant-support'];
  const tenant_id = tenants[Math.floor(Math.random() * tenants.length)];

  const res = http.post(
    `${MOCK_URL}/v1/chat/completions`,
    JSON.stringify({
      tenant_id,
      model_name: 'gpt-4o-mini',
      prompt: 'Summarize recent latency anomalies across active agents.',
      max_tokens: 180,
    }),
    { headers: { 'Content-Type': 'application/json' } }
  );

  const ok = check(res, {
    'chat 200': (r) => r.status === 200,
    'has trace_id': (r) => JSON.parse(r.body).trace_id !== undefined,
  });
  errorRate.add(!ok);
}

function agentRunRequest() {
  const res = http.post(
    `${MOCK_URL}/v1/agent/run`,
    JSON.stringify({
      tenant_id: 'tenant-acme',
      task: 'Inspect active pod readiness and summarize alerts.',
      max_steps: 5,
      simulate_loop: Math.random() < 0.04,
    }),
    { headers: { 'Content-Type': 'application/json' } }
  );

  const ok = check(res, {
    'agent 200': (r) => r.status === 200,
    'has trace_id': (r) => JSON.parse(r.body).trace_id !== undefined,
  });
  errorRate.add(!ok);
}

function getAnomalies() {
  const res = http.get(`${BASE_URL}/api/v1/anomalies/?limit=20`);
  const ok = check(res, { 'anomalies 200': (r) => r.status === 200 });
  errorRate.add(!ok);
}

function healthCheck() {
  const res = http.get(`${BASE_URL}/health`);
  const ok = check(res, { 'health ok': (r) => r.status === 200 });
  errorRate.add(!ok);
}

function getServices() {
  const res = http.get(`${BASE_URL}/api/v1/services/`);
  const ok = check(res, { 'services 200': (r) => r.status === 200 });
  errorRate.add(!ok);
}

export function handleSummary(data) {
  console.log('\n=== SentinelAI Load Test Results ===');
  console.log(`Requests: ${data.metrics.http_reqs.values.count}`);
  console.log(`p95 latency: ${data.metrics.http_req_duration.values['p(95)'].toFixed(1)}ms`);
  console.log(`Error rate: ${(data.metrics.error_rate.values.rate * 100).toFixed(2)}%`);
  console.log(`Peak RPS: ${data.metrics.http_reqs.values.rate.toFixed(0)}`);
  return {};
}
