# SentinelAI (`Sentinel-llm`)

Real-time telemetry ingestion, anomaly scoring, and live alerting platform built with **Apache Kafka**, **FastAPI**, **ONNX Runtime**, **PostgreSQL**, **Redis**, and **React**.

> Currently transitioning toward **Option B+E (LLM / AI-Agent Observability, Guardrails & Closed-Loop Self-Healing)** — see [implementaion_BE.md](implementaion_BE.md) for the full roadmap and pending fixes.

---

## Architecture

```mermaid
flowchart LR
    MS["Mock Microservices (x5 default)\npsutil metrics + app logs\n/route & /inject-anomaly"]
    K["Apache Kafka\nTopics: raw-metrics | raw-logs"]
    KD["Kafdrop UI (:9000)"]

    AC["archiver-consumer\nBatch insert (50)"]
    TA["threshold-alerter\nCPU > 85% | Mem > 90%"]
    ML["ml-inference-consumer\n11 rolling features + ONNX A/B\n(isolation_forest_v1 / lstm_v1)"]

    PG[("PostgreSQL 16 (:5432)\nservices, metrics_history,\nanomaly_events, model_ab_results")]
    RD[("Redis 7 (:6379)\n5s per-service score cache")]

    API["FastAPI (:8000)\nREST API + /docs + WS /ws/live-feed"]
    UI["React Dashboard (:3000)\nLive alert cards + JSON export"]

    MS -->|"raw-metrics & raw-logs"| K
    K --- KD
    K --> AC
    K --> TA
    K --> ML
    AC --> PG
    TA --> PG
    ML <-->|"dedup cache"| RD
    ML --> PG
    PG --> API
    RD --> API
    API -->|"WebSocket live feed"| UI
```

---

## Current Features

- **Simulated Microservice Fleet (`services/mock-service/`):** FastAPI services emitting `psutil` CPU/memory metrics (`1s`) to `raw-metrics` and synthetic application logs (`2s`) to `raw-logs`, with `POST /route` and `POST /inject-anomaly` (`cpu_spike`, `memory_leak`, `latency_spike`, `error_flood`).
- **Multi-Consumer Kafka Pipeline (`pipeline/`):**
  - `archiver_consumer`: batch-upserts `services` and bulk-inserts `metrics_history` into PostgreSQL.
  - `threshold_alerter`: instant rule-based alerting (`threshold_v1`) when CPU > 85% or Memory > 90%.
  - `ml_inference_consumer`: computes 11 rolling/z-score/delta/slope features via `FeatureEngineer`, applies 5s Redis deduplication, routes A/B traffic between `isolation_forest_v1` and `lstm_v1` ONNX models (when `ml/onnx/*.onnx` files are present), and logs results to `anomaly_events` and `model_ab_results`.
- **FastAPI Backend (`api/`):** Auto-generated Swagger (`/docs`) and ReDoc (`/redoc`), REST endpoints under `/api/v1/` (`services`, `metrics`, `anomalies`, `ab-test`), `GET /health`, and `WS /ws/live-feed`.
- **Live React Dashboard (`frontend/`):** Real-time WebSocket feed displaying incoming anomaly cards, model version tags, and JSON copy/download actions.
- **ML Training Notebooks (`ml/notebooks/`):** Colab notebooks (`01_eda.ipynb` – `05_onnx_export.ipynb`) for EDA, Isolation Forest + Optuna, PyTorch LSTM Autoencoder, DistilBERT log fine-tuning, and ONNX export.

---

## Quick Start

### 1. Start the local stack

```bash
docker compose up --build
```

Optional: scale the monitored services (default is 5):

```bash
docker compose up -d --scale mock-service=20
```

> **Note on ML models:** Exported `.onnx` artifacts are gitignored. Place `isolation_forest_v1.onnx` and `lstm_v1.onnx` in `ml/onnx/` to enable ONNX scoring; otherwise `ml-inference-consumer` runs in feature-engineering-only mode while `threshold-alerter` continues alerting.

### 2. Access the interfaces

| Service | URL |
|---|---|
| React Dashboard | `http://localhost:3000` |
| FastAPI Swagger Docs | `http://localhost:8000/docs` |
| Kafdrop (Kafka UI) | `http://localhost:9000` |

### 3. Trigger a live anomaly

Find a running mock-service container and inject a CPU spike:

```bash
docker exec sentinelai-mock-service-1 python -c "import urllib.request; urllib.request.urlopen(urllib.request.Request('http://localhost:8000/inject-anomaly?anomaly_type=cpu_spike', method='POST'))"
```

---

## Testing & Load Testing

```bash
# Pipeline unit tests
pytest pipeline/tests/ -v --cov=pipeline --cov-report=term-missing

# API tests (requires PostgreSQL + Redis running)
pytest api/tests/ -v --cov=api --cov-report=term-missing

# Load test (requires k6)
k6 run load-tests/k6_spike_test.js
```

---

## Project Structure

```text
.
├── api/                    # FastAPI app, DB schema, REST + WebSocket routers, tests
├── frontend/               # React + Vite live anomaly dashboard
├── load-tests/             # k6 spike test script
├── md_files/               # Baseline architecture reference
├── ml/notebooks/           # Colab training & ONNX export notebooks (01–05)
├── pipeline/               # Feature engineering, 3 Kafka consumers, unit tests
├── services/mock-service/  # Monitored FastAPI service + Kafka metric/log emitters
├── .github/workflows/      # GitHub Actions CI (unit tests, API tests, ruff lint)
├── docker-compose.yml      # Local multi-container stack
└── implementaion_BE.md     # Option B+E architecture, fixes, scaling & 12-month plan
```
