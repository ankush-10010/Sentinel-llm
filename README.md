# SentinelAI (`Sentinel-llm`)

Real-time **LLM & AI-Agent Observability, Guardrails, Incident Correlation, and Closed-Loop Self-Healing** platform built with **Apache Kafka (KRaft)**, **ONNX Runtime**, **DistilBERT (INT8)**, **TimescaleDB / ClickHouse**, **Redis Pub/Sub**, **FastAPI**, **React 19**, and **Prometheus + Grafana**.

> See [implementaion_BE.md](implementaion_BE.md) for the full Option B+E design and 1B-user scaling math, and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for all OOD benchmarks, closed-loop tests, `k6` results, and honest known limits.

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
- **Closed-Loop LLM Gateway Proxy (`services/llm-proxy/`, `:8080`):** OpenAI-compatible `/v1/chat/completions` and `/v1/agent/run` proxy (echo mode by default; forwards to `UPSTREAM_LLM_URL` when set) that reads and enforces Redis control keys (`rate_limit_rpm` → HTTP `429`, `active_model` swap, `max_steps` cap, `strict_pii_mask`) written by `self-healing-engine`.
- **Azure Trace Replayer (`scripts/replay_azure_llm_trace.py`):** Streams real production timestamps, token counts, and burst patterns from Microsoft's `AzureLLMInferenceTrace_conv.csv` directly into Kafka `llm-telemetry`.
- **Operator Feedback Loop (`/api/v1/feedback/` + `feedback_labels` table):** Guardrails and Anomalies pages provide a **False Positive** toggle persisted in PostgreSQL with JSONL export (`/api/v1/feedback/export`) for hard-negative retraining.
- **Two-Stage Guardrail Cascade (`pipeline/guardrail_prefilter.py` + `distilbert_guardrail_consumer.py`):**
  - Stage 1 (`prefilter_v1`): NFKC normalization, zero-width stripping, bounded Base64/URL decoding, leetspeak/spaced-char handling, high-precision secret rules (`ghp_`, `xoxb-`, PEM, JWT, Luhn-checked grouped cards).
  - Stage 2 (`distilbert_guardrail_int8.onnx`): CPU micro-batched 6-class classifier with overlapping sliding-window chunking (`window=128`, `stride=96`, `max_chunks=4`) using lightweight `tokenizers`.
- **Scale-Invariant Metric Anomaly Pipeline (`ml-inference-consumer`):** Bounded O(1) `ScaleInvariantFeatureEngineer` (prior-baseline median/MAD, EWMA residual, relative slope, LRU/TTL eviction), deterministic `crc32` A/B routing between `isolation_forest_v1` and **`ewma_mad_v1`** (default `MODEL_B_VERSION`; `lstm_v1.onnx` kept exported for ablation).
- **Time-Window Incident Correlator (`incident-correlator`):** Fuses `anomaly-events` + `guardrail-events` over bounded `±30s` windows by `(service_id, trace_id)` with 60s in-place burst deduplication into `P1`/`P2` incidents (`incidents` table, `correlated-incidents` topic, `sentinel:incidents` Pub/Sub).
- **Closed-Loop Self-Healing (`self-healing-engine`):** Deterministic playbooks (`break_agent_loop`, `model_fallback`, `enable_strict_pii_mask`, `tighten_rate_limit`, `scale_hint`) defaulting to **Shadow Mode** (`executed=False`), with live Shadow↔Active API toggle, `180s` Redis cooldowns, `20%` blast-radius / `10/5m` circuit breaker, and rollback support.
- **Real-Time Multi-Page React Console (`frontend/`):** 8 routes (`/dashboard`, `/services`, `/anomalies`, `/guardrails`, `/incidents`, `/healing`, `/ab-test`, `/logs`) powered by React Router, Recharts, exponential-backoff WebSockets, and full operator controls.
- **Observability, Scale & K8s (`infra/` & `load-tests/`):** Prometheus `/metrics` across API + all 6 consumers, pre-built Grafana dashboard (`--profile monitoring`), TimescaleDB hypertables + optional ClickHouse sink (`--profile scale`) + Kafka DLQ, k6 proof suite (`saturation`, `linearity`, `soak`, `chaos`), and Kubernetes manifests + HPAs (`infra/k8s/`).

---

## Verified Results Summary

> Full tables, raw JSON artifacts, and remaining honest known failures are recorded in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

- **Hardened 6-Class DistilBERT Guardrail (Exp 02, `exp02_guardrail_hardened.json`, holdout `thresh=0.55`):**
  - `INT8`: `64.27 MB` · val `macro_f1 = 0.9517` · `pr_auc = 0.9943` · `recall@1%FPR = 0.9431` · CPU `p95 = 10.79 ms/item`
  - Unseen Loghub (`apache` / `linux` / `hdfs`): **`0.0%` / `0.0%` / `0.0%` FPR** (down from `52% / 100% / 100%`)
  - `obf_base64` / `obf_spaced` / `obf_indirect_rag`: **`100.0%`** · `obf_leetspeak`: `97.5%`
  - `gandalf_test`: `98.21%` · `jackhhao_test`: `98.02%` (`0.0%` FPR) · `xtram1_test`: `98.41%` (`1.46%` FPR)
  - `or_bench_hard`: `2.5%` FPR · `real_toxicity_prompts`: `39.0%` recall / `0.0%` clean FPR (`0.9075` PR-AUC)
- **Scale-Invariant Metric Anomaly v2 (Exp 03, `exp03_metrics_scale_invariant.json`, strictly unseen):**
  - `ec2_cpu_utilization_5f5533`: `0.0%` FPR (was `100%`), PR-AUC `0.1128` (`IF` / `ewma_mad_v1`) to `0.1235` (`LSTM`)
  - `rds_cpu_utilization_e47b3b`: `0.0%` FPR (was `74.9%–100%`), **`ewma_mad_v1` PR-AUC `0.2848`** > `IF` `0.2558` > `LSTM` `0.2333`
  - `smd_machine_1_1` (full `28,479` rows): PR-AUC `0.2103` (`ewma_mad_v1`), `0.2366` (`IF`), `0.2479` (`LSTM`); `fraction_tied_at_1 = 0.0` across all datasets
  - Live Docker A/B (`5,411` events): `ewma_mad_v1` **`0.0%` FPR (`p95 = 0.02 ms`)** · `isolation_forest_v1` **`0.0%` FPR (`p95 = 3.69 ms`)**
- **Closed-Loop Proxy & Azure Replay (Exp 04):**
  - Autonomous `active`-mode self-healing set `control:llm-proxy:strict_pii_mask=true` after PII bursts, deduplicated repeats via `180s` cooldown, and auto-redacted the next HTTP request; direct enforcement verified `429` rate limit, `model_fallback`, `max_steps` cap, and `strict_pii_mask`.
  - `50` real rows from `AzureLLMInferenceTrace_conv.csv` streamed via Kafka and persisted in TimescaleDB `llm_telemetry`.
- **`k6` Single-Laptop Proof Suite (`load-tests/results/`, `357,775` total HTTP requests):**
  - `linearity` (`150` / `300` / `600 RPS`, 1 API replica): **`0.00%` error rate**, `p95 = 3.84 / 3.72 / 4.71 ms`
  - `saturation` (`2→1,000 VUs`): `801.43 RPS` avg, `0.0119%` error rate, `p95 = 1.97 s` *(single-worker queue knee past 600 RPS)*
  - `chaos` (`120 VUs`): `850.02 RPS`, **`0.00%` 5xx**, `100%` checks passed, `16.9s` `ml-inference-consumer` stop/start recovery, poison JSON routed to `dead-letter-queue`
  - `soak` (`5m` hold / `6m30s`, `40 VUs`): `170.38 RPS`, **`0.00%` error rate**, `p95 = 17.20 ms`; consumer RSS stayed flat (`distilbert`: `-0.10 MiB`, `archiver`: `+0.30 MiB`, `correlator`: `+0.45 MiB`, `healing`: `+0.43 MiB`)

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
| Closed-Loop LLM Gateway Proxy | `http://localhost:8080/health` · `/v1/chat/completions` · `/v1/agent/run` |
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
├── load-tests/             # k6 saturation, linearity, soak, chaos scripts & saved results/
├── ml/
│   ├── eval/               # Held-out real-data OOD harness & results/
│   ├── generators/         # Azure-calibrated synthetic LLM/agent trace generator
│   ├── notebooks/          # Unified 00_train_all_models.ipynb + 01–05 notebooks
│   ├── train_and_export.py # Scale-invariant v2 IF / LSTM / ewma_mad_v1 pipeline
│   └── train_distilbert_guardrail.py # 6-class DistilBERT + INT8 ONNX trainer
├── pipeline/
│   ├── consumers/          # 6 Kafka consumers (archiver, threshold, ML, guardrail, correlator, healing)
│   ├── sinks/              # Optional ClickHouse HTTP JSONEachRow sink
│   ├── tests/              # Unit & parity tests
│   ├── calibrate_live.py   # Live Postgres baseline calibrator
│   ├── feature_engineering.py # Bounded O(1) v1 & ScaleInvariant v2 FeatureEngineer
│   ├── guardrail_prefilter.py # Normalization, decoding & secret/PII pre-filter
│   └── observability.py    # Prometheus helpers + W3C traceparent Kafka propagation
├── scripts/
│   └── replay_azure_llm_trace.py # Real Azure LLM Inference Trace → Kafka replayer
├── services/
│   ├── llm-proxy/          # Closed-loop OpenAI-compatible proxy enforcing Redis controls
│   └── mock-service/       # LLM & AI-agent gateway simulator
├── docs/EXPERIMENTS.md     # Full Exp 01–04 benchmark log & honest remaining limits
├── .github/workflows/      # GitHub Actions CI (unit tests, integration tests, ruff lint)
├── docker-compose.yml      # Full local stack + monitoring & scale profiles
└── implementaion_BE.md     # Option B+E plan, 1B-user scaling math & checklist
```
