# SentinelAI (`Sentinel-llm`)

Real-time **LLM & AI-Agent Observability, Guardrails, Incident Correlation, and Closed-Loop Self-Healing** platform built with **Apache Kafka (KRaft)**, **ONNX Runtime**, **DistilBERT (INT8)**, **TimescaleDB / ClickHouse**, **Redis Pub/Sub**, **FastAPI**, **React 19**, and **Prometheus + Grafana**.

> See [implementaion_BE.md](implementaion_BE.md) for the full Option B+E design, 1B-user scaling math, and implementation checklist.

---

## Architecture

```mermaid
flowchart LR
    MS["LLM & Agent Gateway Simulators (x5)\n/v1/chat/completions | /v1/agent/run\n/inject-anomaly + W3C traceparent"]
    K["Apache Kafka KRaft (:9092)\nNo ZooKeeper · 7d retention"]
    KD["Kafdrop UI (:9000)"]

    AC["archiver-consumer (:9100)\nPG/Timescale batch + DLQ\n+ opt-in ClickHouse sink"]
    TA["threshold-alerter (:9101)\nCPU > 85% | Mem > 90%"]
    ML["ml-inference-consumer (:9102)\nO(1) ring buffer + TTL/LRU\nscaler + IF / LSTM ONNX A/B"]
    DG["distilbert-guardrail-consumer (:9103)\nRegex prefilter + INT8 DistilBERT"]
    IC["incident-correlator (:9104)\n±30s window · trace_id fusion\n& burst deduplication"]
    SH["self-healing-engine (:9105)\nShadow/Active · Cooldowns\n20% blast-radius circuit breaker"]

    PG[("TimescaleDB PG16 (:5432)\nCompressed hypertables + 7d retention")]
    CH[("ClickHouse (:8123, optional)\nZSTD columnar + 1m rollups")]
    RD[("Redis 7 (:6379)\nPub/Sub · Cooldowns · Control keys")]

    API["FastAPI (:8000)\nREST · /metrics · /docs\nWS /ws/live-feed"]
    UI["React 19 Console (:3000)\n8-page Router + Recharts"]
    PR["Prometheus (:9090) + Grafana (:3001)\noptional monitoring profile"]

    MS -->|"raw-metrics | raw-logs | llm-telemetry"| K
    K --- KD
    K --> AC
    K --> TA
    K --> ML
    K --> DG
    AC --> PG
    AC -.->|"CLICKHOUSE_URL"| CH
    TA -->|"anomaly-events"| K
    ML -->|"anomaly-events"| K
    DG -->|"guardrail-events"| K
    K --> IC
    IC -->|"correlated-incidents"| K
    K --> SH
    TA --> RD
    ML --> RD
    DG --> RD
    IC --> RD
    SH --> RD
    PG --> API
    RD -->|"Pub/Sub fan-out"| API
    API -->|"WebSocket + REST"| UI
    API --> PR
    ML --> PR
    DG --> PR
    IC --> PR
    SH --> PR
```

---

## Key Capabilities

- **LLM & AI-Agent Gateway Simulator (`services/mock-service/`):** Emits `psutil` infra metrics (`raw-metrics`), structured LLM/agent logs (`raw-logs`), and correlated token/TTFT/TPOT/cost/loop-depth telemetry (`llm-telemetry`) with W3C `traceparent` Kafka headers.
- **Two-Stage Guardrail Cascade (`pipeline/guardrail_prefilter.py` + `distilbert_guardrail_consumer.py`):**
  - Stage 1 (`prefilter_v1`): `<0.2 ms` regex allow/flag for benign health/cache lines and obvious PII/injections.
  - Stage 2 (`distilbert_guardrail_int8.onnx`): CPU micro-batched 6-class classifier (`normal`, `prompt_injection`, `pii_leak`, `toxicity`, `agent_loop_error`, `provider_timeout`) using lightweight `tokenizers` (`tokenizer.json`, zero PyTorch runtime bloat).
- **Metric Anomaly Pipeline (`ml-inference-consumer`):** Bounded O(1) `FeatureEngineer` (ring buffers + LRU/TTL eviction), `scaler_v1.onnx`, deterministic `crc32` A/B routing between `isolation_forest_v1` and `lstm_v1` (10-step sliding window), full-tick scoring with 5s atomic alert cooldowns, and live calibration (`pipeline/calibrate_live.py`).
- **Time-Window Incident Correlator (`incident-correlator`):** Fuses `anomaly-events` + `guardrail-events` over bounded `±30s` windows by `(service_id, trace_id)` with 60s in-place burst deduplication into `P1`/`P2` incidents (`incidents` table, `correlated-incidents` topic, `sentinel:incidents` Pub/Sub).
- **Closed-Loop Self-Healing (`self-healing-engine`):** Deterministic playbooks (`break_agent_loop`, `model_fallback`, `enable_strict_pii_mask`, `tighten_rate_limit`, `scale_hint`) defaulting to **Shadow Mode** (`executed=False`), with live Shadow↔Active API toggle, `180s` Redis cooldowns, `20%` blast-radius / `10/5m` circuit breaker, and rollback support.
- **Real-Time Multi-Page React Console (`frontend/`):** 8 routes (`/dashboard`, `/services`, `/anomalies`, `/guardrails`, `/incidents`, `/healing`, `/ab-test`, `/logs`) powered by React Router, Recharts, exponential-backoff WebSockets, and full operator controls.
- **Observability, Scale & K8s (`infra/` & `load-tests/`):** Prometheus `/metrics` across API + all 6 consumers, pre-built Grafana dashboard (`--profile monitoring`), TimescaleDB hypertables + optional ClickHouse sink (`--profile scale`) + Kafka DLQ, k6 proof suite (`saturation`, `linearity`, `soak`, `chaos`), and Kubernetes manifests + HPAs (`infra/k8s/`).

---

## Verified Local & Colab Results

> Only measurements directly recorded from this workspace's exported metadata and live Docker run are listed below. k6 load tests are provisioned in `load-tests/` and have not yet been executed on target hardware.

- **6-Class DistilBERT Guardrail (`ml/onnx/guardrail_metadata.json`, `5,546` rows, 80/20 stratified val split):**
  - `FP32`: `255.58 MB` · `macro_f1 = 0.9403` · `anomaly_pr_auc = 0.9923` · `recall_at_1pct_fpr = 0.9004`
  - `INT8`: `64.30 MB` (`~4×` smaller) · `macro_f1 = 0.9299` · `anomaly_pr_auc = 0.9899` · `recall_at_1pct_fpr = 0.8963`
- **Live Metric Calibration (`GET /api/v1/ab-test/timeline?bucket_minutes=2` on Docker `mock-service` fleet):**
  - `isolation_forest_v1`: dropped from `60.6%–87.8%` false-positive rate (uncalibrated) to **`0.21%–0.63%`** (`16:50–16:54 UTC`, scoring 100% of ticks); `p95` CPU latency `6.53 ms`.
  - `lstm_v1`: `0.0%` steady-state false-positive rate (`16:50–16:54 UTC`); `p95` CPU latency **`0.52 ms`**.
- **Live Cross-Stream Correlation (`GET /api/v1/incidents/`):**
  - Simultaneous `agent_loop` (`tr-9288a45e52c2`) + `cpu_spike` produced **1** deduplicated `P1` incident (`agent_loop_resource_exhaustion`, `event_count = 10`, `peak_score = 1.0`, combining `distilbert_guardrail_int8`, `prefilter_v1`, `isolation_forest_v1`, and `threshold_v1`).

---

## Quick Start

### 1. Train / Export Models (or Place Existing Exports in `ml/onnx/`)
Run [ml/notebooks/00_train_all_models.ipynb](ml/notebooks/00_train_all_models.ipynb) on Google Colab (T4 GPU). Download `SentinalAI_models/` from Google Drive and place its contents in `ml/onnx/`:
`scaler_v1.onnx`, `isolation_forest_v1.onnx`, `lstm_v1.onnx`, `model_metadata.json`, `distilbert_guardrail_int8.onnx`, `distilbert_tokenizer/`, and `guardrail_metadata.json`.

### 2. Launch the Stack
```bash
# Core platform (Kafka KRaft, TimescaleDB, Redis, 5x mock-service, 6 consumers, API, React UI)
docker compose up -d --build

# Include Prometheus (:9090) and Grafana (:3001, admin/sentinel)
docker compose --profile monitoring up -d --build

# Include optional ClickHouse cold/columnar store (:8123)
docker compose --profile scale up -d
```

| Service | URL |
|---|---|
| React Ops Console | `http://localhost:3000` |
| FastAPI Swagger / Metrics | `http://localhost:8000/docs` · `http://localhost:8000/metrics` |
| Kafdrop (Kafka UI) | `http://localhost:9000` |
| Prometheus *(monitoring profile)* | `http://localhost:9090` |
| Grafana *(monitoring profile)* | `http://localhost:3001` (`admin` / `sentinel`) |
| ClickHouse HTTP *(scale profile)* | `http://localhost:8123` |

### 3. Run Benchmarks & Tests
- **Out-of-domain ML eval harness:** `python -m ml.eval.benchmark` (evaluates unseen NAB CloudWatch files + held-out HuggingFace `test` splits + custom probes).
- **Live Docker baseline calibration:** `docker compose exec ml-inference-consumer python /app/calibrate_live.py --apply`
- **k6 Proof Suite:** see [load-tests/run_benchmarks.md](load-tests/run_benchmarks.md).
- **Kubernetes / Cloud Showcase:** see [infra/k8s/DEPLOY.md](infra/k8s/DEPLOY.md).

---

## Project Structure

```text
.
├── api/                    # FastAPI app, TimescaleDB schema, REST/WS routers, /metrics, tests
├── frontend/               # React 19 + Vite 8 multi-page console (Router + Recharts)
├── infra/
│   ├── clickhouse/         # ZSTD columnar schema & 1m materialized rollups
│   ├── k8s/                # Namespaces, Deployments, HPAs, secrets example, DEPLOY.md
│   └── monitoring/         # Prometheus config + provisioned Grafana dashboard
├── load-tests/             # k6 saturation, linearity, soak, chaos scripts & runbook
├── ml/
│   ├── eval/               # Held-out real-data benchmark harness
│   ├── generators/         # Azure-calibrated synthetic LLM/agent trace generator
│   ├── notebooks/          # Unified 00_train_all_models.ipynb + 01–05 notebooks
│   ├── train_and_export.py # Leakage-free multi-service IF + LSTM ONNX pipeline
│   └── train_distilbert_guardrail.py # 6-class DistilBERT + INT8 ONNX trainer
├── pipeline/
│   ├── consumers/          # 6 Kafka consumers (archiver, threshold, ML, guardrail, correlator, healing)
│   ├── sinks/              # Optional ClickHouse HTTP JSONEachRow sink
│   ├── tests/              # Unit & parity tests
│   ├── calibrate_live.py   # Live Postgres baseline calibrator
│   ├── feature_engineering.py # Bounded O(1) ring buffer + TTL/LRU FeatureEngineer
│   ├── guardrail_prefilter.py # <0.2ms regex pre-filter & 6-class label schema
│   └── observability.py    # Prometheus helpers + W3C traceparent Kafka propagation
├── services/mock-service/  # LLM & AI-agent gateway simulator
├── .github/workflows/      # GitHub Actions CI (unit tests, integration tests, ruff lint)
├── docker-compose.yml      # Full local stack + monitoring & scale profiles
└── implementaion_BE.md     # Option B+E plan, 1B-user scaling math & checklist
```
