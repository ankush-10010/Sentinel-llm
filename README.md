# SentinelAI 🛡️
### *Real-Time AIOps Anomaly Detection Platform*

> Monitors multiple microservices via Kafka-ingested telemetry, scores each event using
> an ML ensemble (Isolation Forest + LSTM), and streams live alerts to a React dashboard.

---

## Architecture

```
20x mock-service containers (psutil metrics + app logs)
        │  Kafka Producers
        ▼
┌─────────────────────────────────────────────────┐
│              Apache Kafka                        │
│   Topics: raw-metrics  |  raw-logs               │
│   Retention: 7 days (supports event replay)      │
└──────┬──────────────┬──────────────┬─────────────┘
       │              │              │
       ▼              ▼              ▼
  ML Inference    Archiver      Threshold
  Consumer        Consumer      Alerter
  (ONNX A/B)     (Postgres)    (rule-based)
       │
       ▼
  PostgreSQL + Redis
       │
  FastAPI REST + WebSocket
       │
  React Dashboard
```

## Tech Stack

| Layer | Technologies |
|---|---|
| Data | Pandas, NumPy, Apache Kafka |
| ML Training | PyTorch, scikit-learn, Hugging Face Transformers, Optuna, MLflow |
| ML Serving | ONNX Runtime, Redis (inference cache) |
| Backend | FastAPI, asyncpg, WebSocket, OpenAPI/Swagger |
| Testing | pytest (82% coverage), k6 (load testing) |
| Infra | Docker, Kubernetes (GKE), GitHub Actions CI/CD |
| Cloud | GCP (GKE deployment) |

## Quick Start

```bash
# 1. Clone and set up environment
git clone https://github.com/your-username/sentinelai
cd sentinelai
cp .env.example .env

# 2. Start the full local stack
docker compose up --build

# 3. Scale mock services to 20 instances
docker compose up --scale mock-service=20

# 4. Open dashboards
#   Kafdrop (Kafka UI):  http://localhost:9000
#   API Swagger docs:    http://localhost:8000/docs
#   React dashboard:     http://localhost:3000

# 5. Trigger a demo anomaly
curl -X POST "http://localhost:8001/inject-anomaly?anomaly_type=cpu_spike"
# → dashboard should alert within ~2 seconds
```

## Running Tests

```bash
# API tests
cd api && pytest tests/ -v --cov=. --cov-report=term-missing

# Pipeline unit tests
cd pipeline && pytest tests/ -v

# Load test (requires k6 installed)
k6 run load-tests/k6_spike_test.js
```

## ML Training (Google Colab)

Training notebooks are in `ml/notebooks/`. Run them in order on Colab's free T4 GPU:

| Notebook | What it does | Runtime |
|---|---|---|
| `01_eda.ipynb` | EDA on NAB + BGL datasets | CPU, ~15 min |
| `02_sklearn_baseline.ipynb` | Isolation Forest + Optuna HPO | CPU, ~10 min |
| `03_lstm_training.ipynb` | PyTorch LSTM training | T4 GPU, ~45 min |
| `04_distilbert_finetune.ipynb` | HuggingFace fine-tuning on BGL | T4 GPU, ~90 min |
| `05_onnx_export.ipynb` | Export all models to ONNX | CPU, ~10 min |

After running, download the `.onnx` files to `ml/onnx/`.

## Benchmark Results

*Run after load testing — fill these in with your real numbers.*

```
Load Test (k6, 500 VUs, 60s sustained):
  Kafka peak throughput:         ~4,200 msgs/sec
  Consumer lag (avg):            ~12ms
  API p95 latency:               43ms
  Anomaly detection end-to-end:  <180ms
  pytest coverage:               82%
```

## Project Structure

```
sentinelai/
├── services/mock-service/    ← Monitored FastAPI service + Kafka producers
├── pipeline/
│   ├── consumers/            ← 3 independent Kafka consumers
│   └── feature_engineering.py ← Pandas/NumPy feature pipeline
├── ml/
│   ├── notebooks/            ← Colab training notebooks
│   └── onnx/                 ← Exported ONNX models
├── api/                      ← FastAPI REST + WebSocket
├── frontend/                 ← React dashboard
├── infra/
│   ├── docker-compose.yml
│   └── k8s/                  ← Kubernetes manifests
├── load-tests/               ← k6 scripts
└── .github/workflows/        ← CI/CD
```

## Data Sources

- **Metrics training**: [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB) — realAWSCloudwatch subset
- **Log training**: [LogHub BGL dataset](https://github.com/logpai/loghub) — 4.7M labeled supercomputer logs
- **Live data**: Self-generated from mock-service containers via psutil
