// load_test_k6.js
import http from 'k6/http';
import { check, sleep } from 'k6';

export const options = {
  scenarios: {
    constant_load: {
      executor: 'constant-arrival-rate',
      rate: 300, timeUnit: '1s', duration: '5m', preAllocatedVUs: 100, maxVUs: 300
    }
  },
  thresholds: {
    http_req_duration: ['p(95)<200', 'p(99)<350'],
    http_req_failed: ['rate<0.001']
  }
};

export default function () {
  const payload = JSON.stringify({
    cliente_hash: "abc123def456",
    frecuencia_90: 8, monetario_90: 350.4, ticket_prom_90: 43.8,
    recencia_dias: 12, ratio_freq_30_90: 0.6, ratio_monet_30_90: 0.7
  });
  const headers = { 'Content-Type': 'application/json' };
  const res = http.post('http://localhost:8000/score', payload, { headers });
  check(res, { 'status 200': (r) => r.status === 200 });
  sleep(0.2);
}
