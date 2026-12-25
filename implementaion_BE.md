# SentinelAI Option B+E Implementation Plan
### *Real-Time LLM / AI-Agent Observability, Guardrails & Closed-Loop Self-Healing*

> **Target Architecture:** Option B+E — AIOps + Real-Time LLM/Agent Guardrails, Metric+Log Incident Correlation, and Closed-Loop Self-Healing built on SentinelAI.  
> **Hardware Profile:** 1× Intel i7 + NVIDIA GPU laptop (ML training, ONNX export, GPU benchmarks) + 1× Intel i7 integrated-GPU laptop (Docker/K8s stack, k6 load generator, CPU serving/UI) + **$0 / low-cost** cloud & CI tiers.

---

## 1. Current Status Checklist

> Strictly verified against the repository on disk (post-cleanup). `[x]` indicates code that exists and is implemented today (even if it requires fixes listed in Section 2); `[ ]` indicates missing or incomplete work.

### Verified Implemented (`[x]`)
- [x] **Local Docker Compose Infrastructure (`docker-compose.yml`)**: Kafka in **KRaft mode** (`confluentinc/cp-kafka:7.5.0`, 168h retention, ZooKeeper removed), Kafdrop (`:9000`), PostgreSQL 16 (`:5432`), Redis 7 (`:6379`), `mock-service` (`replicas: 5`), 3 pipeline consumers (`archiver-consumer`, `threshold-alerter`, `ml-inference-consumer`), `api` (`:8000`), and `frontend` (`:3000` on Node 22).
- [x] **LLM & AI-Agent Gateway Simulator (`services/mock-service/`)**:
  - `main.py`: FastAPI lifespan starting `MetricsEmitter`, `LogEmitter`, and `LLMEmitter`; endpoints `GET /health`, `POST /v1/chat/completions`, `POST /v1/agent/run`, and `POST /inject-anomaly` (`prompt_injection`, `pii_leak`, `toxicity`, `agent_loop`, `ttft_spike`, `context_overflow`, plus infra spikes).
  - `llm_emitter.py`: emits event-driven & background LLM/agent telemetry (`ttft_ms`, `tpot_ms`, `tokens_in/out`, `cost_usd`, `loop_depth`, `trace_id`) to Kafka topic `llm-telemetry`.
  - `metrics_emitter.py`: emits `psutil` process/host metrics every `1.0s` to Kafka topic `raw-metrics`.
  - `log_emitter.py`: emits normal & labeled anomaly LLM/agent logs (`prompt_injection`, `pii_leak`, `toxicity`, `agent_loop_error`, `provider_timeout`) to Kafka topic `raw-logs`.
- [x] **Feature Engineering Module (`pipeline/feature_engineering.py`)**: `FeatureVector` (11 features) and bounded O(1) `FeatureEngineer` (`window_seconds=60`, `max_services=5000`, `ttl_seconds=900`) using circular buffers + incremental mean/std/z-score/delta/OLS slope with LRU+TTL eviction; covered by 10 unit/parity/eviction tests in `pipeline/tests/test_feature_engineering.py`.
- [x] **Rule-Based Threshold Alerter (`pipeline/consumers/threshold_alerter.py`)**: consumes `raw-metrics` and inserts `threshold_v1` alerts (`CPU > 85%`, `MEM > 90%`) into `anomaly_events`.
- [x] **Archiver & ML Inference Consumers (`pipeline/consumers/`)**:
  - `archiver_consumer.py`: routes `raw-metrics` → `metrics_history`, `raw-logs` → `logs_history`, and `llm-telemetry` → `llm_telemetry` (`BATCH_SIZE=50`), upserts `services`, ensures tables exist on startup, and polls Kafka via `asyncio.to_thread`.
  - `ml_inference_consumer.py`: loads ONNX sessions from `ml/onnx/` with graceful fallback when absent, deduplicates per-service scores in Redis (`last_score:{service_id}`, TTL 5s), uses deterministic `zlib.crc32` A/B routing, maintains bounded 10-step LSTM sequence buffers, computes calibrated MSE / IsolationForest scores, logs every scored event to `model_ab_results`, and polls via `asyncio.to_thread`.
- [x] **FastAPI Backend & Idempotent Schema (`api/`)**:
  - `main.py` & `db.py`: `asyncpg` pool + `redis.asyncio` lifespan, CORS middleware, auto-generated `/docs` & `/redoc`, and idempotent `create_tables()` for `services`, `metrics_history`, `anomaly_events`, and `model_ab_results`.
  - Routers: `health.py` (`GET /health`), `services.py` (`GET /api/v1/services/`, `/{service_id}`), `metrics.py` (`GET /api/v1/metrics/`, `/{service_id}`), `anomalies.py` (`GET /api/v1/anomalies/`, `POST /{anomaly_id}/acknowledge`), `ab_test.py` (`GET /api/v1/ab-test/results`, `/timeline`), and `ws.py` (`WS /ws/live-feed`).
- [x] **Minimal Live Alert Feed UI (`frontend/src/App.jsx`, `frontend/src/index.css`)**: React 19 + Vite 8 single-page feed rendering WebSocket events with Copy JSON and Download JSON actions.
- [x] **Colab & Local ML Pipeline (`ml/train_and_export.py`, `ml/train_distilbert_guardrail.py`, `ml/notebooks/01`–`05`)**: unified metric training/export (`FeatureEngineer` + `scaler_v1.onnx`), 6-class DistilBERT guardrail trainer + dynamic INT8 quantization (`distilbert_guardrail_int8.onnx`), and Colab/local auto-detection in `02`–`05`.
- [x] **CI Workflow & Starter Load Test**: `.github/workflows/ci.yml` (pipeline unit tests, Postgres+Redis API integration job with `--cov-fail-under=80`, `ruff` lint) and `load-tests/k6_spike_test.js`.
- [x] **Repo Dead-Code & Stale-Asset Cleanup**: 10 unused Vite template assets/screenshots/brainstorm drafts deleted (`frontend/src/App.css`, `frontend/src/assets/*`, `frontend/public/icons.svg`, `frontend/README.md`, `ml/notebooks/*.jpeg`, `md_files/project_roadmap.md`, `md_files/domain_compute_constraints.md`) and unused imports/env vars cleaned across 6 active files.

### Remaining Work (`[ ]`)
- [ ] **Trained & Exported ONNX Artifacts (`ml/onnx/`)**: `ml/onnx/` does not exist in repo (ignored in `.gitignore`); `scaler_v1.onnx`, `isolation_forest_v1.onnx`, `lstm_v1.onnx`, and `distilbert_guardrail_int8.onnx` must be trained, parity-tested, and tracked via DagsHub/MLflow or local artifact store.
- [x] **Bounded O(1) Feature State & Eviction (Month 2)**: replaced `FeatureEngineer`'s unbounded `Dict[str, pd.DataFrame]` with O(1) ring buffers + LRU/TTL eviction (`max_services=5000, ttl_seconds=900`). *(Remaining in Month 3: align notebook features with `FeatureVector` and export `StandardScaler` / `scaler_v1.onnx`.)*
- [x] **Unified Training–Serving Feature Pipeline & Scaler Parity (Month 3 code)**: shared `FeatureEngineer` pipeline in `ml/train_and_export.py`, Colab/local notebook parity (`02`, `03`, `05`), `scaler_v1.onnx` + `model_metadata.json` loading in `ml_inference_consumer.py`, and `pipeline/tests/test_onnx_parity.py`. *(Run Notebook `05` in Colab or `python -m ml.train_and_export` locally to populate `ml/onnx/` binaries.)*
- [x] **ML Inference Consumer Core Fixes (Month 1)**: replaced 10× `np.repeat` LSTM hack with 10-step sliding sequence buffer, fixed ONNX score extraction (LSTM sequence MSE & IsolationForest decision score), switched to deterministic `zlib.crc32`, fixed `model_ab_results` logging indentation, and moved Kafka polls to `asyncio.to_thread` across all 3 consumers.
- [x] **Archiver Consumer Log/Metric Separation (Month 1)**: separated `raw-logs` into `logs_history` table (`api/db.py` + `archiver_consumer.py`).
- [x] **Kafka KRaft Migration (Month 1)**: removed `zookeeper` from `docker-compose.yml` and configured `cp-kafka:7.5.0` in KRaft mode.
- [x] **Option B+E LLM / AI-Agent Simulator & Trace Generator (Month 4)**: replaced VRP `/route` in `services/mock-service/` and `load-tests/k6_spike_test.js` with `/v1/chat/completions` & `/v1/agent/run`, added `llm-telemetry` topic & PostgreSQL `llm_telemetry` archiving, and built `ml/generators/agent_trace_gen.py` (Azure LLM Trace calibration + labeled multi-step agent traces).
- [x] **DistilBERT Guardrail Training, INT8 Quantization & Pre-Filter (Month 5 code)**: built `<0.2ms` cascade pre-filter (`pipeline/guardrail_prefilter.py` + `GUARDRAIL_LABELS`), 6-class DistilBERT trainer + INT8 quantization & PR-AUC/Recall@1%FPR benchmark (`ml/train_distilbert_guardrail.py`), and upgraded `04_distilbert_finetune.ipynb`. *(Run `04_distilbert_finetune.ipynb` in Colab or `python -m ml.train_distilbert_guardrail` locally to generate `distilbert_guardrail_int8.onnx`; Month 6 wires the live Kafka guardrail consumer.)*
- [x] **DistilBERT Guardrail Kafka Consumer (Month 6)**: deployed `distilbert-guardrail-consumer` on `raw-logs` & `llm-telemetry` (regex pre-filter + micro-batched `distilbert_guardrail_int8.onnx`), writing to `guardrail_events`, Kafka `guardrail-events`, and Redis Pub/Sub `sentinel:guardrails`.
- [x] **Time-Window Metric + Log Incident Correlator (Month 7)**: built `pipeline/consumers/incident_correlator.py` joining `anomaly-events` + `guardrail-events` over bounded `[t - 30s, t + 30s]` windows by `(service_id, trace_id)` with burst deduplication, added `incidents` table + `/api/v1/incidents/` router, and wired Kafka `correlated-incidents` + Redis Pub/Sub `sentinel:incidents` + `docker-compose.yml`.
- [x] **Closed-Loop Self-Healing Engine (Month 8)**: built `pipeline/consumers/self_healing_engine.py` consuming `correlated-incidents` with deterministic playbooks, default Shadow Mode (`executed=False`), live Active Mode toggle (`sentinel:healing:mode`), Redis cooldowns (`180s`), blast-radius circuit breaker (`20%` cap + `10/5m` rate cap + manual reset), rollback support, `healing_actions` table + `/api/v1/healing/` router, Kafka `healing-actions`, Redis Pub/Sub `sentinel:healing`, and `docker-compose.yml`.
- [x] **Redis Pub/Sub WebSocket Fan-Out (Month 6)**: replaced 1s Postgres polling in `api/routers/ws.py` with a shared Redis Pub/Sub listener (`sentinel:anomalies`, `sentinel:guardrails`, `sentinel:incidents`, `sentinel:healing`) fanning out to bounded client queues, and wired real-time publishing across `ml_inference_consumer.py`, `threshold_alerter.py`, and `distilbert_guardrail_consumer.py`.
- [ ] **API Hardening & Schema Extensions**: JWT auth, rate limiting, `ab_test.py` `bucket_minutes >= 1` validation, `anomalies.py` 404 handling, env-driven CORS, and Alembic migrations.
- [x] **TimescaleDB Hypertables & ClickHouse Scale Sink (Months 9 & 11)**: TimescaleDB hypertables/compression/retention in `api/db.py`, optional `ClickHouseSink` (`pipeline/sinks/clickhouse_sink.py`) + ZSTD schema (`infra/clickhouse/schema.sql`), `scale` Compose profile (`:8123` / `:9009`), and Kafka `dead-letter-queue` routing for malformed records in `archiver_consumer.py`.
- [x] **Multi-Page React Console (Month 9)**: upgraded `frontend/` with React Router + Recharts across `/dashboard`, `/services`, `/anomalies`, `/guardrails`, `/incidents`, `/healing`, `/ab-test`, and `/logs`, exponential-backoff WS auto-reconnect (`useLiveFeed.js`), REST hydration, Acknowledge/Resolve/Rollback/Shadow-Active controls, and `GET /api/v1/logs/`.
- [x] **OpenTelemetry Trace Propagation, Prometheus & Grafana (Month 10)**: added W3C `traceparent` propagation (`mock-service` → Kafka headers → consumers → API middleware), Prometheus `/metrics` exporters on FastAPI (`:8000`) and all 6 pipeline consumers (`:9100–9105`), and optional `monitoring` Compose profile with pre-built Grafana dashboard (`infra/monitoring/`). *(Remaining in Month 12: `infra/k8s/` manifests + HPA.)*
- [x] **Kubernetes Manifests, Cloud Guide & Final README (Month 12)**: authored `infra/k8s/` (`namespace`, `configmap`, `secrets.example`, `pvc-onnx`, `api` + HPA, `consumers` + HPAs, `frontend`, `DEPLOY.md`) and rebuilt `README.md` with Mermaid architecture diagram and strictly verified local/Colab metrics. *(Remaining: execute `load-tests/run_benchmarks.md` on target hardware, run `ml/eval/benchmark.py` in Colab after retraining, and deploy live cloud showcase.)*

---

## 2. Exact Changes & Fixes Required in Current Codebase

### 2.1 Obsolete Items Already Cleared (by `@cleaner`)
- **Deleted (10 unused files + empty `frontend/src/assets/`)**: `frontend/src/App.css`, `frontend/src/assets/hero.png`, `frontend/src/assets/react.svg`, `frontend/src/assets/vite.svg`, `frontend/public/icons.svg`, `frontend/README.md`, `ml/notebooks/Output2ndNotebook.jpeg`, `ml/notebooks/trainingLost_2ndNotebook.jpeg`, `md_files/project_roadmap.md`, `md_files/domain_compute_constraints.md`. (`frontend/public/favicon.svg` was kept as `frontend/index.html` references it.)
- **Dead imports/config cleaned in 6 active files**: `api/routers/services.py` (unused `Query`), `api/routers/ws.py` (unused `get_db` and `broadcast()` helper), `pipeline/feature_engineering.py` (unused `field`), `pipeline/tests/test_feature_engineering.py` (unused `pytest`), `services/mock-service/main.py` (unused `json`, `random`, `psutil`), `docker-compose.yml` (unused `DATABASE_URL` on `mock-service`).
- **Note**: `md_files/final_architecture.md` is superseded by this document (`implementaion_BE.md`) and can be archived or removed once B+E scaffolding begins. VRP `/route`, `log_emitter.py`, `load-tests/k6_spike_test.js`, and `ml/notebooks/01_eda.ipynb` were intentionally retained until refactored in the steps below.

### 2.2 File-by-File Fixes & Refactor Plan

| File | Current Bug / Gap (Exact Lines) | Exact Required Change |
|---|---|---|
| `pipeline/consumers/archiver_consumer.py` | **L83, L50–69**: subscribes to `["raw-metrics", "raw-logs"]` and writes both into `metrics_history`, inserting `NULL` metrics for log events and discarding `log_line`/`level`/`true_label`. **L90**: blocking `consumer.poll(1.0)` inside `async def run()`. | Split batch routing by `msg.topic()`: write `raw-metrics` to `metrics_history`, `raw-logs` to a new `logs_history` table, and `llm-telemetry` to `llm_telemetry`. Wrap `consumer.poll()` in `await asyncio.to_thread(...)` (or run Kafka poll loop in a dedicated thread feeding an `asyncio.Queue(maxsize=2000)`). |
| `pipeline/feature_engineering.py` | **L87, L95–110**: `_history: Dict[str, pd.DataFrame]` grows unboundedly across ephemeral UUID `service_id`s and performs `pd.concat` + `np.polyfit` on every event. **L54–76**: 11 features do not match Notebooks `02`/`03` (`hour`, `dayofweek`, `roll_mean_5/12/24`, etc.), and no `StandardScaler` is applied. | Replace `pd.DataFrame` dict with a `TTLCache` / LRU-bounded dict (`max_services=5000, ttl=900s`) holding O(1) fixed-size NumPy circular buffers (`maxlen=60`). Compute mean/std via Welford/incremental sums and slope via closed-form OLS on fixed indices. Export a shared `FeatureSchema` used identically in training notebooks and serving, plus apply serialized `StandardScaler` (JSON stats or `scaler_v1.onnx`). |
| `pipeline/consumers/ml_inference_consumer.py` | **L54**: `hash(service_id) % 100` is non-deterministic across restarts (`PYTHONHASHSEED`). **L66–72**: `np.repeat(features, 10, axis=1)` feeds a static single frame 10× instead of a real temporal window. **L78**: `np.clip(result[0].flatten()[0], 0.0, 1.0)` misinterprets both LSTM `(1,10,F)` reconstruction tensor and `skl2onnx` IsolationForest class output (`-1`/`1`). **L117**: blocking `consumer.poll(0.5)`. **L150–182**: `INSERT INTO model_ab_results` is indented inside `if score >= ANOMALY_THRESHOLD:`, omitting normal events. | Replace `hash()` with `zlib.crc32(service_id.encode()) % 100`. Maintain a bounded `deque(maxlen=10)` sequence buffer per `service_id` (warm-up guard until `len == 10`). For LSTM ONNX, compute `mse = np.mean((recon - seq) ** 2)` and normalize via calibrated training percentile (`p99`) into `[0, 1]`; for `skl2onnx` IsolationForest, use `zipmap=False` and map `decision_function` (`result[1]`) via calibrated sigmoid/min-max. Move `model_ab_results` insert outside the `if score >= ANOMALY_THRESHOLD:` block. Publish anomaly events to Redis Pub/Sub `sentinel:anomalies` and Kafka `anomaly-events`. Move `consumer.poll()` to `asyncio.to_thread`. |
| `pipeline/consumers/threshold_alerter.py` | **L75**: blocking `consumer.poll(0.5)` in `async def run()`. Only checks `cpu_percent` and `memory_percent`. | Wrap `consumer.poll()` in `asyncio.to_thread`. Publish fired alerts to Redis Pub/Sub `sentinel:anomalies` and Kafka `anomaly-events` so the Incident Correlator and WS receive them immediately. Add LLM/agent hard thresholds (`loop_depth > MAX_LOOP_DEPTH`, `ttft_ms > SLA_TTFT_MS`, `tokens_per_min > BUDGET`). |
| `pipeline/requirements.txt` | **L1–7**: lacks `transformers` / `tokenizers`, `cachetools`, `prometheus-client`, `opentelemetry-api`, `opentelemetry-sdk`. | Pin `tokenizers`, `cachetools`, `prometheus-client`, and OpenTelemetry packages (keep `onnxruntime` for CPU serving without shipping full PyTorch in runtime containers). |
| `api/routers/ws.py` | **L19–67** (`L39–62` loop): polls Postgres `SELECT ... FROM anomaly_events WHERE id > $1` every `1.0s` per connected client; `_connections` (L16) only tracks count and does not fan out. | Subscribe once to Redis Pub/Sub (`sentinel:anomalies`, `sentinel:incidents`, `sentinel:healing`) in a background manager task and push events to each client's bounded `asyncio.Queue(maxsize=100)` (dropping oldest on slow consumers). Support topic/channel filtering via query param. |
| `api/routers/ab_test.py` | **L44–63**: `bucket_minutes: int = 5` has no lower bound; `bucket_minutes=0` causes `ZeroDivisionError` in SQL `% $1`. | Change signature to `bucket_minutes: int = Query(5, ge=1, le=60)` and return calibrated PR/latency metrics alongside confusion counts when ground-truth/ack labels exist. |
| `api/routers/anomalies.py` | **L45–61**: `acknowledge` returns `200 OK` even when `anomaly_id` does not exist. | Use `UPDATE ... RETURNING id` and raise `HTTPException(status_code=404, detail="Anomaly not found")` if no row is updated. Add optional `is_true_positive: bool` feedback field for online precision tracking. |
| `api/main.py` & `api/db.py` | `api/main.py` **L59** hardcodes `allow_origins`; lacks JWT auth, rate limiting, and `/metrics` endpoint. `api/db.py` **L6–56** lacks B+E tables and Alembic migrations. | Read `CORS_ORIGINS` from env; add JWT dependency (using `SECRET_KEY` already defined in `docker-compose.yml` L172), slowapi/Redis rate limiter, and Prometheus `/metrics`. Add `logs_history`, `llm_telemetry`, `guardrail_events`, `incidents`, and `healing_actions` tables (managed via Alembic). |
| `api/tests/conftest.py` & `api/tests/` | `conftest.py` **L19–27** uses `ASGITransport(app=app)` without triggering lifespan (`app.state.db_pool`/`redis` remain unset); `api/tests/test_health.py` only tests 4 non-DB routes while `.github/workflows/ci.yml` **L79** enforces `--cov-fail-under=70`. | Add lifespan-aware / asyncpg-mocked & integration fixtures in `conftest.py` and full test modules (`test_services.py`, `test_metrics.py`, `test_anomalies.py`, `test_ab_test.py`, `test_ws.py`, `test_guardrails.py`, `test_healing.py`) raising coverage to **≥80%**. |
| `services/mock-service/` (`main.py`, `log_emitter.py`, `metrics_emitter.py`) | `main.py` **L51–99** implements VRP `/route` (`RouteRequest`, OR-Tools/ALNS); `log_emitter.py` **L24–53** emits OR-Tools/ALNS log lines. | Refactor into an **LLM & AI-Agent Gateway Simulator**: replace `/route` with `/v1/agent/run` & `/v1/chat/completions`, emit `llm-telemetry` (TTFT, TPOT, `tokens_in/out`, `tool_calls`, `loop_depth`, `model_name`, `trace_id`) and realistic LLM/agent logs + attack payloads (`prompt_injection`, `pii_leak`, `toxicity`, `agent_loop`, `context_overflow`) in `/inject-anomaly`. |
| `frontend/src/App.jsx` & `frontend/package.json` | `App.jsx` **L10** hardcodes `ws://localhost:8000/ws/live-feed` (ignoring `VITE_WS_URL`/`VITE_API_URL` in `docker-compose.yml` L189–190); **L64** uses array index `key={idx}`; no WS reconnect, no REST hydration, no Acknowledge action, single view only. | Read `import.meta.env.VITE_WS_URL` & `VITE_API_URL`; add exponential-backoff WS reconnect + initial REST fetch; key by `evt.id`; install `react-router-dom` & `recharts`; build `/dashboard`, `/services`, `/anomalies`, `/guardrails`, `/incidents`, `/healing`, `/ab-test`, and `/logs`. |
| `docker-compose.yml` | **L6–40** uses ZooKeeper + single Kafka broker; lacks DistilBERT consumer, Incident Correlator, Self-Healing engine, and monitoring stack. | Switch `cp-kafka:7.5.0` to **KRaft** (`KAFKA_PROCESS_ROLES=broker,controller`, remove `zookeeper`). Add services `distilbert-guardrail-consumer`, `incident-correlator`, `self-healing-engine`, and optional `monitoring` profile (Prometheus + Grafana). |
| `ml/notebooks/` (`01`–`05`) | `01_eda.ipynb` uses toy `np.random.normal` stub; `02` & `03` fit `StandardScaler` without exporting it and use features incompatible with `FeatureEngineer`; `05_onnx_export.ipynb` **cell 8** has typo `distillbert_finetune` vs `04_distilbert_finetune.ipynb` `distilbert_finetuned`. | Fix directory typo in `05_onnx_export.ipynb`; import shared `FeatureSchema` from `pipeline/`; export `scaler_v1.onnx` alongside `isolation_forest_v1.onnx` and `lstm_v1.onnx`; add multi-dataset B+E notebooks for prompt-injection, toxic-chat, PII, Azure LLM traces, and agent loops. |
| `load-tests/k6_spike_test.js` & `README.md` | `k6_spike_test.js` **L40–57** hits `POST /route`; `README.md` **L96–105** lists unverified placeholder metrics (`4,200 msgs/sec`, `43ms` p95, `82%` coverage) and references non-existent `infra/` & `ml/onnx/`. | Split k6 suite into `saturation.js`, `linearity.js`, `soak.js`, and `chaos.js` targeting `/v1/agent/run` + API endpoints. Update `README.md` strictly with measured benchmark artifacts after Phase 5/6 verification. |

---

## 3. Target System Architecture (Option B+E)

```
┌────────────────────────────────────────────────────────────────────────────┐
│  SOURCES: LLM / AI-Agent Gateways + Simulated Agent Services (OTel trace_id)│
│   • psutil infra metrics ─────────────────────────▶ Kafka: raw-metrics      │
│   • App/agent structured logs + prompts/responses ▶ Kafka: raw-logs         │
│   • Token, TTFT, TPOT, tool-depth, cost events ───▶ Kafka: llm-telemetry    │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │  Apache Kafka (KRaft, no ZooKeeper, 7d retention)
       ┌────────────────────────┼────────────────────────┬────────────────────┐
       ▼                        ▼                        ▼                    ▼
┌──────────────┐     ┌────────────────────┐    ┌──────────────────┐   ┌──────────────┐
│ Archiver     │     │ Metric Anomaly     │    │ DistilBERT       │   │ Threshold    │
│ Consumer     │     │ Consumer (ONNX)    │    │ Guardrail/Log    │   │ Alerter      │
│              │     │                    │    │ Consumer (ONNX)  │   │              │
│ Splits by    │     │ O(1) ring buffer + │    │                  │   │ Hard SLAs &  │
│ topic →      │     │ TTL eviction +     │    │ Regex pre-filter │   │ agent-loop   │
│ PG /         │     │ scaler_v1.onnx +   │    │ + INT8 DistilBERT│   │ step limits  │
│ Timescale /  │     │ IF / LSTM seq(10)  │    │ (Injection, PII, │   │              │
│ ClickHouse   │     │ A/B crc32 routing  │    │  Toxicity, Error)│   └──────┬───────┘
└──────────────┘     └─────────┬──────────┘    └────────┬─────────┘          │
                               │                        │                    │
                               ▼                        ▼                    ▼
                     ┌─────────────────────────────────────────────────────────┐
                     │  Kafka: anomaly-events  &  guardrail-events             │
                     └───────────────────────────┬─────────────────────────────┘
                                                 ▼
                     ┌─────────────────────────────────────────────────────────┐
                     │  Time-Window Metric + Log Incident Correlator           │
                     │  • Joins [t-30s, t+30s] by (service_id, trace_id)       │
                     │  • Deduplicates bursts → correlated-incidents + PG      │
                     └───────────────────────────┬─────────────────────────────┘
                                                 ▼
                     ┌─────────────────────────────────────────────────────────┐
                     │  Closed-Loop Self-Healing Engine                        │
                     │  • Cooldowns (Redis TTL) + Blast-Radius Circuit Breaker │
                     │  • Shadow Mode (log-only) vs Active Mode + Rollback     │
                     │  • Actions: rate-limit, model fallback, loop-break, HPA │
                     └───────────────────────────┬─────────────────────────────┘
                                                 │
       ┌─────────────────────────────────────────┴─────────────────────────────┐
       ▼                                                                       ▼
┌──────────────────────────────┐                                 ┌──────────────────────────┐
│ Redis Pub/Sub + Cache        │                                 │ Prometheus + Grafana     │
│ • sentinel:anomalies         │                                 │ + OpenTelemetry Collector│
│ • sentinel:incidents         │                                 │ • Lag, p95 ONNX, TTD,    │
│ • sentinel:healing           │                                 │   FPR, healing counters  │
└──────────────┬───────────────┘                                 └──────────────────────────┘
               ▼
┌──────────────────────────────┐      ┌─────────────────────────────────────────────────┐
│ FastAPI REST + WebSocket     │─────▶│ React Multi-Page Ops & Guardrails Console       │
│ JWT, Rate Limit, OpenAPI     │      │ /dashboard /guardrails /incidents /healing /ab  │
└──────────────────────────────┘      └─────────────────────────────────────────────────┘
```

### Key Architectural Subsystems

1. **Kafka KRaft Backbone**:
   - Eliminate ZooKeeper in `docker-compose.yml` using `KAFKA_PROCESS_ROLES=broker,controller` and `KAFKA_NODE_ID=1`.
   - Topics: `raw-metrics`, `raw-logs`, `llm-telemetry`, `guardrail-events`, `anomaly-events`, `correlated-incidents`, `healing-actions`, and `dead-letter-queue` (DLQ for poison/malformed payloads).
   - Partition key: `service_id` (or `tenant_id:service_id`) to guarantee per-entity ordering for sliding windows and correlation.

2. **Unified Training–Serving Feature Pipeline & ONNX Scaler**:
   - Single `pipeline/feature_schema.py` defining exact ordered feature names and transform math shared between `ml/notebooks/` and `pipeline/feature_engineering.py`.
   - Export fitted scikit-learn `StandardScaler` to `scaler_v1.onnx` (via `skl2onnx`) and chain `[features] -> scaler_v1.onnx -> model.onnx` (or fuse inside a single ONNX pipeline graph) so zero training–serving skew is possible.
   - Add LLM/agent telemetry features alongside infra metrics: `ttft_ms`, `tpot_ms`, `tokens_in`, `tokens_out`, `token_ratio`, `tool_call_rate`, `loop_depth`, `error_rate_1m`, `cpu_z_score`, `memory_trend_slope`.

3. **Bounded O(1) / Ring-Buffer State**:
   - Per-service state stored in a `TTLCache(maxsize=5000, ttl=900)` (evicting stopped/ephemeral containers automatically).
   - Each service slot holds a fixed-width pre-allocated NumPy ring buffer (`shape=(60, F)` for 1-minute stats and `shape=(10, F)` for LSTM input) + O(1) running Welford mean/M2 variance and incremental OLS slope (`O(1)` per tick instead of `pd.concat` + `np.polyfit`).

4. **DistilBERT Guardrail & Log Classifier on `raw-logs` / `llm-telemetry`**:
   - Two-stage cascade for throughput and $0 CPU friendliness:
     1. **Fast Pre-Filter (<0.2ms)**: regex/Aho-Corasick for obvious PII (`SSN`, `email`, `API keys`, `credit card`) and known fatal stack signatures.
     2. **Quantized INT8 DistilBERT ONNX (`distilbert_guardrail_int8.onnx`)**: multi-label / multi-head classifier scoring `{normal, prompt_injection, toxicity, pii_risk, agent_loop_error, infra_timeout_oom}`.
   - Runs in batch micro-windows (`batch_size=16`, `max_wait=20ms`) in `distilbert-guardrail-consumer` on CPU (i7 integrated-GPU laptop) or CUDAExecutionProvider (i7+NVIDIA laptop).

5. **Time-Window Metric + Log Incident Correlator**:
   - Consumes both `anomaly-events` (metrics/thresholds) and `guardrail-events` (DistilBERT/log alerts).
   - Maintains a bounded sliding correlation buffer `[t - 30s, t + 30s]` keyed by `service_id` (and `trace_id` when present).
   - Rule + score fusion: e.g., `(latency_spike OR cpu_spike) + (agent_loop_error OR timeout)` within 30s promotes from isolated signal to a deduplicated `P1/P2` incident in `incidents` with root-cause summary (e.g., *"Runaway tool loop driving 4.2s TTFT + 93% CPU"*).

6. **Closed-Loop Self-Healing Engine (Safe Autonomy)**:
   - Consumes `correlated-incidents` and selects deterministic playbooks:
     - `prompt_injection` / `toxicity` burst → tighten tenant rate limit / quarantine session key in Redis.
     - `agent_loop_error` → inject `max_steps` override / trip agent tool-call circuit breaker via control webhook.
     - `provider_timeout` / `ttft_spike` → switch active LLM route from primary model to fallback model in Redis config.
     - `memory_leak` / `cpu_spike` → emit K8s HPA scale hint or graceful worker recycle webhook.
   - **Safety Guardrails (Mandatory)**:
     - **Shadow Mode (Default)**: computes and logs `proposed_action` to `healing_actions` (`executed=False`, `mode='shadow'`) without mutating live traffic until operator promotes playbook to active.
     - **Cooldowns**: Redis key `heal:cooldown:{service_id}:{action}` (`NX EX 180`) prevents remediation oscillation.
     - **Blast-Radius Circuit Breaker**: halts all automated actions if `>20%` of active services are currently under mitigation or if `>N` actions fire in 5 minutes (requires manual reset via `/api/v1/healing/circuit-breaker/reset`), plus post-action 60s health check with automatic rollback.

7. **Redis Pub/Sub WebSocket Fan-Out**:
   - Consumers publish JSON payloads to `sentinel:anomalies`, `sentinel:guardrails`, `sentinel:incidents`, `sentinel:healing`.
   - FastAPI API workers maintain one shared Redis Pub/Sub listener feeding per-client bounded `asyncio.Queue`s—eliminating per-client 1s Postgres polling and scaling across multiple API replicas.

8. **Polyglot Storage Migration Path**:
   - **Stage 1 (Dev / Months 1–5)**: PostgreSQL 16 (control plane + time-series) + Redis 7 (cache, dedup, cooldowns, Pub/Sub).
   - **Stage 2 (Months 6–8)**: **TimescaleDB** (`timescale/timescaledb:latest-pg16`) converting `metrics_history` & `llm_telemetry` to compressed hypertables with 7-day automatic chunk drop policies—zero SQL dialect rewrite.
   - **Stage 3 (Months 9–12 / Scale)**: **ClickHouse** for high-volume `metrics_history`, `logs_history`, and `llm_telemetry` (ZSTD columnar compression, TTL partitions, materialized 1m/1h rollups) while keeping **PostgreSQL** exclusively for transactional metadata (`services`, `incidents`, `healing_actions`, `ab_experiments`).

9. **OpenTelemetry + Prometheus / Grafana**:
   - Propagate W3C `traceparent` (`trace_id`) from `mock-service` HTTP requests → Kafka message headers → pipeline consumers → `incidents`.
   - Expose `/metrics` via `prometheus_client` on FastAPI and all consumers (`sentinel_kafka_consumer_lag`, `sentinel_onnx_inference_seconds`, `sentinel_guardrail_flags_total`, `sentinel_incident_ttd_seconds`, `sentinel_healing_actions_total`).
   - Provision pre-built Grafana dashboards alongside the React ops console.

---

## 4. Free Datasets & Synthetic Generators

| Dataset | Source / Access | Size / Subset (Laptop-Friendly) | Role in Option B+E |
|---|---|---|---|
| **`deepset/prompt-injections`** | HuggingFace Hub (`datasets`), Apache-2.0 | ~662 train/test labeled prompts (+ augmented paraphrases) | Binary prompt-injection / jailbreak guardrail training & FPR calibration |
| **`lmsys/toxic-chat`** | HuggingFace Hub (`datasets`), `toxicchat0124` | ~10K real user–LLM conversations (toxicity + jailbreak flags) | Adversarial prompt toxicity & jailbreak detection on `raw-logs` / `llm-telemetry` |
| **`ai4privacy/pii-masking-200k`** | HuggingFace Hub (`datasets`) | Stratified 25K–50K subset (from 200K) | PII leakage detection & masking validation (emails, keys, phone, SSN, addresses) |
| **Azure LLM Inference Trace** | Microsoft AzurePublicDataset (`AzureLLMInferenceTrace`, GitHub) | Coding & conversation traces (timestamps, context tokens, generated tokens) | Calibrates realistic token-burst distributions, TTFT/TPOT anomalies, and k6 arrival curves |
| **NAB (`numenta/NAB`)** | GitHub (`realAWSCloudwatch` + `combined_windows.json`) | ~17 labeled CloudWatch CSVs (CPU, network, latency) | Unsupervised/semi-supervised baseline benchmarking (Isolation Forest & LSTM Autoencoder) |
| **BGL (`logpai/loghub`)** | GitHub (`BGL_2k.log` / `BGL.log`) | 2K–50K labeled system log lines | Supplementary infra error classification (`OOM`, `timeout`, `kernel` errors) |
| **Labeled Synthetic Agent-Loop Generator** | Deterministic Python script (`ml/generators/agent_trace_gen.py`) | Configurable (e.g., 50K labeled traces) | Generates ground-truth multi-step agent traces: normal DAG vs infinite tool-call loops, cascading retries, context-window blowups, and correlated metric+log failure windows for PR-AUC & TTD evaluation |

---

## 5. 1B-User Scaling Math & Testing / Proof Plan

### 5.1 1B-User Scaling Math (Order-of-Magnitude Capacity Model)

> **Crucial architectural distinction:** 1B end-users generate telemetry through LLM/agent gateways; only `~10K–100K` SRE/ML operators connect to the WebSocket dashboard.

- **Ingress Volume**:
  - `1B` total users → assume `20%` DAU = `200M` DAU, `10` LLM/agent turns/user/day = `2.0B` turns/day.
  - Average turn rate = `2.0e9 / 86,400 ≈ 23,150 turns/sec`.
  - With `4×` diurnal peak factor and `4` telemetry events/turn (`1` metric snapshot + `1` prompt log + `1` response log + `1` tool/trace event):
    - **Peak ingress ≈ `370K events/sec` (~`400K–500K events/sec` design target)**.
  - At `~1 KB/event` avg JSON/Protobuf payload → **`400–500 MB/s` peak** (`~35–43 TB/day` raw).
- **Kafka KRaft Partitioning**:
  - Target `1–2 MB/s` per partition → **`256–512` partitions** across `raw-metrics`, `raw-logs`, and `llm-telemetry` on a multi-AZ Kafka cluster (replication factor `3`, `acks=1` for telemetry, LZ4/ZSTD producer compression reducing wire bandwidth ~3–4× to `~125 MB/s`).
- **Compute &Tiered Inference Shedding**:
  - **Metric ONNX (Scaler + IF/LSTM)**: `~2–4 ms/event` on 1 CPU thread ≈ `250–500 events/s/core` → `~1,000` vCPU cores at `400K/s` (or `~250` cores with `batch_size=32` vectorized ONNX).
  - **DistilBERT Guardrail Cascade**: Running DistilBERT on 100% of `200K logs/s` on CPU is prohibitive (`~15 ms` single = `66/s/core` → `3,000` cores). Instead:
    1. Regex/entropy/Aho-Corasick pre-filter + semantic cache (hash of normalized prompt template in Redis) resolves/skips `~75%` of benign health/repeat traffic at `<0.2 ms`.
    2. Remaining `~50K events/s` go to dynamic-batched INT8 DistilBERT on GPU (`~2,000 seq/s` per NVIDIA L4/T4 GPU) → **`~25–30 GPUs`** globally at peak.
- **Bounded State Memory**:
  - `FeatureEngineer` O(1) ring buffer per active entity: `60 steps × 16 float32 × 4 B ≈ 3.84 KB` (+ ~1 KB metadata = `~5 KB/entity`).
  - `1M` active service/session keys across a `256`-partition consumer fleet = `~3,900` keys/partition ≈ **`~20 MB` RAM per partition** (strictly capped by TTL/LRU eviction).
- **Storage & Retention**:
  - ClickHouse ZSTD columnar compression (`~8–10×` on repetitive logs/metrics): `40 TB/day raw` → **`~4–5 TB/day` compressed** (`~30–35 TB` for 7-day hot SSD tier; `1m/1h` materialized rollups `< 500 GB/month` for 1-year retention).
  - PostgreSQL handles only control-plane tables (`services`, `incidents`, `healing_actions` — `< 50 GB`).
- **WebSocket Fan-Out**:
  - Redis Pub/Sub sharded channels (`sentinel:incidents:{tenant_shard}`) fan out to stateless WS edge pods (`~10K` connections/pod = `10` pods for `100K` concurrent ops users), decoupled completely from the 1B-user data plane.

### 5.2 Testing & Proof Plan

| Verification Layer | Tooling / Method | Pass Criteria (Proof Gate) |
|---|---|---|
| **Unit & Integration Tests** | `pytest` + `pytest-asyncio` + `pytest-cov` in GitHub Actions (Postgres 16 + Redis 7 services) | **`≥ 80%` line coverage** on both `api/` and `pipeline/` (`--cov-fail-under=80`); tests for ring-buffer TTL eviction, deterministic `crc32` A/B split, `ab_test` validation, 404 acks, Redis Pub/Sub WS, and self-healing cooldowns + blast-radius circuit breaker. |
| **ONNX Numerical Parity** | `pytest` parity suite (`tests/test_onnx_parity.py`) | Max absolute diff `≤ 1e-4` between scikit-learn/PyTorch FP32 reference and `scaler_v1.onnx` / `isolation_forest_v1.onnx` / `lstm_v1.onnx`; `≥ 99%` label agreement & `< 1.0%` PR-AUC degradation between FP32 and INT8-quantized DistilBERT ONNX. |
| **k6 Saturation Test** | `load-tests/k6_saturation.js` (step VUs `50 → 1000`) | Identify exact single-laptop throughput knee (`msgs/sec`) where API `p95 > 200ms` or Kafka consumer lag diverges. |
| **k6 Linearity Test** | `load-tests/k6_linearity.js` (`1` vs `2` vs `4` pipeline consumer replicas) | Confirm `≥ 1.7×` throughput scaling from `1 → 2` replicas under partitioned Kafka topics. |
| **k6 Soak Test** | `load-tests/k6_soak.js` (`60 min` sustained load at 70% knee) | Flat consumer RSS memory (`< 5%` growth over 60m, proving ring-buffer + TTL eviction fixed the `_history` leak) and bounded Kafka lag (`< 500ms`). |
| **k6 Chaos Test** | `load-tests/k6_chaos.js` + fault injection (kill Redis, pause Postgres, send malformed JSON, trigger `error_flood` + `agent_loop`) | Zero consumer crashes, malformed records routed to DLQ, WS reconnects cleanly, and Self-Healing shadow mode logs exact expected remediation within cooldown rules. |
| **ML & Detection Benchmarks** | Offline eval harness (`ml/eval/benchmark.py`) on NAB, `deepset/prompt-injections`, `lmsys/toxic-chat`, `ai4privacy/pii-masking-200k`, Azure trace, and synthetic agent loops | Report **PR-AUC**, **Recall @ 1% FPR**, **End-to-End TTD (p50/p95 ms)** from Kafka produce → correlated incident → WS client receipt, and **Shadow-Mode False-Action Rate (`< 1%`)**. |

---

## 6. 12-Month Phased Roadmap (Tailored to Your Two Laptops & $0 Stack)

> **Device Split:**  
> - **Laptop A (i7 + NVIDIA GPU):** PyTorch/HuggingFace fine-tuning, Optuna HPO, ONNX FP32→INT8 export, GPU batch inference benchmarks, MLflow logging.  
> - **Laptop B (i7 integrated GPU):** Docker Compose / Minikube runtime, Kafka KRaft + Postgres + Redis, CPU ONNX serving, k6 load generator, React dashboard dev, remote demo client.  
> - **$0 / Low-Cost Infra:** Local Docker + Minikube, DagsHub free MLflow, HuggingFace Hub free model/dataset hosting, GitHub Actions free CI (2,000 min/mo), Vercel free frontend + Oracle Cloud Always-Free / GCP $300 trial credits for final cloud showcase.

| Month | Phase & Focus | Concrete Deliverables & Machine Split | Exit Gate |
|---|---|---|---|
| **M1** | **Core Bug Fixes & Kafka KRaft** | Fix `archiver_consumer.py` (`raw-logs` → `logs_history`), non-blocking Kafka polls, `crc32` A/B split, `model_ab_results` logging, `ab_test.py` `ge=1`, `anomalies.py` 404. Migrate `docker-compose.yml` to **Kafka KRaft** (drop ZooKeeper). *(Laptop B)* | `docker compose up` healthy without ZooKeeper; `ruff` + existing tests green. |
| **M2** | **Bounded O(1) Features & Test Foundation** | Refactor `FeatureEngineer` to `TTLCache` + NumPy ring buffers + O(1) Welford/OLS. Fix `conftest.py` lifespan/DB test mocks; expand `api/tests/` and `pipeline/tests/` to **≥80% coverage**. *(Laptop B)* | CI `--cov-fail-under=80` passing; 0 memory growth in 100K-event micro-benchmark. |
| **M3** | **Unified Scaler, NAB Baselines & ONNX Parity** | Align `FeatureSchema` across `ml/notebooks/` and `pipeline/`. Train Isolation Forest + PyTorch `LSTMAutoencoder` on NAB + Azure LLM trace; export `scaler_v1.onnx`, `isolation_forest_v1.onnx`, `lstm_v1.onnx`; fix 10-step LSTM buffer & MSE scoring. *(Laptop A trains → Laptop B serves)* | `test_onnx_parity.py` passes (`atol ≤ 1e-4`); real non-dummy A/B scores in Postgres. |
| **M4** | **LLM/Agent Simulator & Synthetic Loop Generator** | Replace VRP `/route` in `services/mock-service/` with `/v1/agent/run` & `/v1/chat/completions` (`llm-telemetry` + structured agent logs). Build `ml/generators/agent_trace_gen.py` (normal vs runaway tool loops/timeouts). *(Laptop B)* | `/inject-anomaly` triggers realistic `prompt_injection`, `pii_leak`, `agent_loop`, `ttft_spike`. |
| **M5** | **DistilBERT Guardrail Training & INT8 Export** | Fine-tune DistilBERT on `deepset/prompt-injections`, `lmsys/toxic-chat`, `ai4privacy/pii-masking-200k` (25K–50K subset), and synthetic agent logs; track runs on DagsHub MLflow; quantize to `distilbert_guardrail_int8.onnx`. *(Laptop A GPU)* | PR-AUC & Recall@1%FPR logged; INT8 latency `< 15ms` on Laptop B CPU. |
| **M6** | **Guardrail Consumer & Redis Pub/Sub WS** | Deploy `distilbert-guardrail-consumer` (regex pre-filter + INT8 ONNX batching) on `raw-logs` / `llm-telemetry`. Replace 1s Postgres polling in `api/routers/ws.py` with Redis Pub/Sub fan-out. *(Laptop B)* | Guardrail alerts stream to WS in `< 200ms` end-to-end without DB polling. |
| **M7** | **Time-Window Metric + Log Incident Correlator** | Build `incident-correlator` joining `anomaly-events` + `guardrail-events` over `[t-30s, t+30s]` by `(service_id, trace_id)` with burst deduplication and `incidents` table + API router. *(Laptop B)* | Correlated incident combines CPU/TTFT spike + error/injection log into 1 incident record. |
| **M8** | **Closed-Loop Self-Healing (Shadow → Active)** | Implement `self-healing-engine` with Redis cooldowns, blast-radius circuit breaker (`20%` cap + global kill-switch), shadow mode (`executed=False`), and auto-rollback verification for rate-limit, model fallback, and agent loop break. *(Laptop B)* | 0 false-actions in 24h shadow run; active mode mitigates injected `agent_loop` within 5s. |
| **M9** | **Multi-Page React Console & TimescaleDB** | Upgrade `frontend/` with React Router + Recharts (`/dashboard`, `/services`, `/anomalies`, `/guardrails`, `/incidents`, `/healing`, `/ab-test`, `/logs`), WS reconnect, and Shadow/Active toggles. Enable TimescaleDB hypertables + retention in Docker. *(Laptop B)* | Full B+E operational workflow controllable from browser UI. |
| **M10** | **OpenTelemetry, Prometheus & Grafana** | Add OTel `trace_id` propagation across gateway → Kafka → consumers → incidents. Expose `/metrics` on API & all consumers; add Prometheus + Grafana Compose profile. *(Laptop B)* | End-to-end trace view & live consumer lag / ONNX p95 / TTD panels in Grafana. |
| **M11** | **k6 Proof Suite & ClickHouse Scale Path** | Run k6 `saturation`, `linearity` (Laptop B serving, Laptop A/B k6), `60m soak`, and `chaos` benchmarks. Add optional ClickHouse sink adapter for `metrics_history` & `logs_history` + retention/rollups. *(Laptop A + Laptop B)* | Verified soak memory stability, scaling ratio, p95 TTD, and DLQ chaos recovery numbers recorded. |
| **M12** | **Kubernetes, Free Cloud Showcase & Final Polish** | Author `infra/k8s/` manifests + HPA; validate on local Minikube (Laptop B) and deploy demo stack to GCP `$300` credits / Oracle Always-Free + Vercel frontend. Update `README.md` strictly with verified benchmark results and demo walkthrough. *(Laptop A + B)* | Live reproducible demo, documented 1B-scale math, and verified benchmarks published. |
