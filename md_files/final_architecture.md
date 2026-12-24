# 🏗️ SentinelAI — Full Final Architecture
### *AIOps Anomaly Detection Platform*

---

## 🎯 What It Actually Is

A platform that watches **20 simulated microservices** running in Docker, ingests their metrics and logs in real-time via Kafka, scores each event for anomalies using an ML ensemble, and displays everything on a live React dashboard. You can trigger real anomalies on-demand during a demo.

**The killer demo line:**
> *"I open a terminal, hit one endpoint, and the dashboard lights up with an alert within 2 seconds. The system detected a real latency spike in Service-07 and classified the log output as an OOM anomaly — entirely autonomously."*

---

## 🗺️ Full Data Flow (End to End)

```
┌──────────────────────────────────────────────────────────────┐
│                    DATA SOURCES LAYER                        │
│                                                              │
│  k6 Load Tester ──────────────────────────────────────────▶  │
│                   20x FastAPI "mock-service" containers      │
│                   (same image, docker-compose scale=20)      │
│                                                              │
│  Each service every 1 second emits:                          │
│   • psutil metrics: CPU%, RAM%, request latency, error rate  │
│   • Python log lines: INFO / WARN / ERROR from app logic     │
│   • /inject-anomaly endpoint for demo-triggered spikes       │
└─────────────────────┬────────────────────────────────────────┘
                      │  Kafka Producers (one per service)
                      ▼
┌──────────────────────────────────────────────────────────────┐
│                    KAFKA INGESTION LAYER                     │
│                                                              │
│   Topic: raw-metrics  ──────────────┐                        │
│   Topic: raw-logs     ──────────────┤  3 independent         │
│   Topic: anomaly-events (output) ◀──┘  consumer groups       │
│                                                              │
│   Kafdrop UI: visual dashboard of topics, offsets, lag       │
└──────┬──────────────┬───────────────┬────────────────────────┘
       │              │               │
       │       (same raw-metrics topic, 3 independent consumers)
       ▼              ▼               ▼
┌────────────┐ ┌────────────┐ ┌─────────────────┐
│ ML         │ │ Archiver   │ │ Threshold Alerter│
│ Inference  │ │ Service    │ │ (rule-based)     │
│ Service    │ │            │ │                  │
│            │ │ Pandas     │ │ Simple checks:   │
│ Feature    │ │ batch write│ │ CPU > 90%        │
│ engineering│ │ to         │ │ Error rate > 5%  │
│ (Pandas,   │ │ PostgreSQL │ │                  │
│  NumPy)    │ │            │ │ Publishes to     │
│            │ │            │ │ anomaly-events   │
│ ONNX       │ └────────────┘ └─────────────────┘
│ inference: │
│  Model A:  │  ← Kafka justification: 3 consumers on the
│  Isolation │    same stream, fully independent, no coord.
│  Forest    │    Archiver writes at batch speed.
│            │    Alerter fires instantly on threshold.
│  Model B:  │    ML service runs async inference.
│  LSTM      │    None of them know about each other.
│            │
│  A/B split │  ← 50/50 by service_id hash
│  per event │
└──────┬─────┘
       │  anomaly scores + log classifications
       ▼
┌──────────────────────────────────────────────────────────────┐
│                    STORAGE LAYER                             │
│                                                              │
│  PostgreSQL                                                  │
│  ├── metrics_history    (raw time-series, 7-day retention)   │
│  ├── anomaly_events     (scored events, model_version, score)│
│  ├── model_ab_results   (per-event: which model, latency)    │
│  └── services           (service registry)                   │
│                                                              │
│  Redis                                                       │
│  └── inference_cache    (service_id → last score, TTL=5s)    │
│      Prevents re-scoring duplicate events in burst           │
└──────┬───────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│                    API LAYER (FastAPI)                       │
│                                                              │
│  REST endpoints (OpenAPI/Swagger auto-generated):            │
│  GET  /api/v1/services                — list all services    │
│  GET  /api/v1/metrics/{id}?window=5m  — recent metrics       │
│  GET  /api/v1/anomalies?limit=50      — anomaly feed         │
│  POST /api/v1/anomalies/{id}/ack      — acknowledge alert    │
│  GET  /api/v1/ab-test/results         — model comparison     │
│  POST /api/v1/inject-anomaly          — demo trigger         │
│  GET  /api/v1/health                  — k8s liveness probe   │
│                                                              │
│  WebSocket:                                                  │
│  WS   /ws/live-feed  — streams anomaly events in real-time   │
│                                                              │
│  Auth: JWT Bearer tokens                                     │
│  Tests: pytest, 80%+ coverage                                │
│  Docs: /docs (Swagger UI), /redoc                            │
└──────┬───────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│                    FRONTEND (React)                          │
│                                                              │
│  Pages:                                                      │
│  /dashboard   — live metric graphs + anomaly markers         │
│  /services    — grid of 20 service health cards              │
│  /anomalies   — feed of all detected events + ack button     │
│  /ab-test     — Model A vs B: precision, recall, latency     │
│  /logs        — real-time log stream, anomalies highlighted  │
│                                                              │
│  WebSocket connection → updates charts without polling       │
│  Recharts for time-series graphs                             │
└──────────────────────────────────────────────────────────────┘
```

---

## 🤖 ML Pipeline (Separate from the Serving Stack)

```
TRAINING (happens on Google Colab, not in the app)
─────────────────────────────────────────────────

NAB realAWSCloudwatch CSVs
        │
        ▼
Notebook 01: EDA
  Pandas / NumPy / Matplotlib / Seaborn
  Visualize distributions, anomaly ratios,
  rolling statistics, correlation heatmaps

        │
        ▼
Notebook 02: sklearn Baselines
  Isolation Forest, One-Class SVM, LOF
  Optuna HPO on contamination, n_estimators
  MLflow logs: params, metrics, artifacts

        │
        ▼
Notebook 03: PyTorch LSTM
  Sequence model on rolling windows
  Train from scratch on NAB time-series
  Optuna HPO on hidden_size, num_layers, lr
  MLflow logs: loss curves, val F1, model weights

        │
        ▼
Notebook 04: HuggingFace DistilBERT
  Fine-tune on BGL log dataset (10K ALERT + 40K normal)
  HF Trainer API, learning rate warmup, eval_steps
  Output: log_anomaly_classifier weights

        │
        ▼
Notebook 05: ONNX Export
  PyTorch LSTM → ONNX (onnxruntime CPU inference)
  DistilBERT   → ONNX (3.2× faster than native)
  Quantize with dynamic int8 for CPU deployment
  MLflow: register best models as "isolation_forest_v1",
          "lstm_v1", "log_classifier_v1"

        ▼
   ONNX models committed to repo → loaded by Inference Service
```

---

## 📦 Repository Structure

```
sentinelai/
│
├── services/
│   └── mock-service/               ← The 20 simulated microservices
│       ├── main.py                 ← FastAPI app with real business logic
│       ├── metrics_emitter.py      ← psutil → Kafka producer (raw-metrics)
│       ├── log_emitter.py          ← Python logging → Kafka producer (raw-logs)
│       ├── anomaly_injector.py     ← /inject-anomaly endpoint logic
│       ├── requirements.txt
│       └── Dockerfile
│
├── pipeline/
│   ├── consumers/
│   │   ├── ml_inference_consumer.py   ← reads raw-metrics, runs ONNX models
│   │   ├── archiver_consumer.py       ← reads raw-metrics, batch writes to PG
│   │   └── threshold_alerter.py       ← reads raw-metrics, rule-based alerts
│   ├── feature_engineering.py         ← Pandas/NumPy transforms
│   ├── inference_engine.py            ← ONNX runtime + A/B routing
│   ├── log_processor.py               ← text preprocessing + DistilBERT ONNX
│   └── redis_cache.py                 ← inference caching
│
├── ml/
│   ├── notebooks/
│   │   ├── 01_eda.ipynb               ← Colab: EDA on NAB + BGL
│   │   ├── 02_sklearn_baseline.ipynb  ← Colab: Isolation Forest + Optuna
│   │   ├── 03_lstm_training.ipynb     ← Colab: PyTorch LSTM + Optuna
│   │   ├── 04_distilbert_finetune.ipynb ← Colab: HF fine-tuning on BGL
│   │   └── 05_onnx_export.ipynb       ← Colab: ONNX conversion + quantization
│   ├── models/
│   │   ├── isolation_forest.py
│   │   ├── lstm_model.py
│   │   └── log_classifier.py
│   └── onnx/
│       ├── lstm_v1.onnx               ← committed to repo after training
│       ├── isolation_forest_v1.onnx
│       └── log_classifier_v1.onnx
│
├── api/
│   ├── main.py                        ← FastAPI app entrypoint
│   ├── routers/
│   │   ├── metrics.py
│   │   ├── anomalies.py
│   │   ├── services.py
│   │   └── ab_test.py
│   ├── models/                        ← Pydantic schemas
│   │   ├── metric.py
│   │   └── anomaly_event.py
│   ├── db.py                          ← SQLAlchemy + asyncpg
│   ├── cache.py                       ← Redis client
│   ├── auth.py                        ← JWT
│   └── tests/
│       ├── test_metrics.py            ← pytest
│       ├── test_anomalies.py
│       ├── test_ab_test.py
│       └── conftest.py
│
├── frontend/
│   ├── src/
│   │   ├── pages/
│   │   │   ├── Dashboard.jsx
│   │   │   ├── Services.jsx
│   │   │   ├── Anomalies.jsx
│   │   │   ├── ABTest.jsx
│   │   │   └── Logs.jsx
│   │   ├── components/
│   │   │   ├── MetricChart.jsx        ← Recharts time-series
│   │   │   ├── ServiceCard.jsx
│   │   │   ├── AnomalyFeed.jsx        ← WebSocket-powered
│   │   │   └── ModelComparison.jsx
│   │   └── hooks/
│   │       └── useWebSocket.js
│   └── package.json
│
├── infra/
│   ├── docker-compose.yml             ← Full local dev stack
│   ├── docker-compose.test.yml        ← For CI testing
│   ├── k8s/
│   │   ├── namespace.yaml
│   │   ├── api-deployment.yaml
│   │   ├── pipeline-deployment.yaml
│   │   ├── mock-service-deployment.yaml
│   │   ├── hpa.yaml                   ← Horizontal Pod Autoscaler
│   │   ├── configmap.yaml
│   │   └── ingress.yaml
│   └── monitoring/
│       ├── prometheus.yaml
│       └── grafana-dashboard.json
│
├── data/
│   ├── download_nab.sh                ← pulls NAB from GitHub
│   └── download_bgl.sh                ← pulls BGL from LogHub
│
├── load-tests/
│   └── k6_spike_test.js               ← 500 VUs, 60s, latency + throughput
│
├── .github/
│   └── workflows/
│       ├── ci.yml                     ← pytest + lint on every PR
│       └── cd.yml                     ← build → push Docker Hub → deploy GKE
│
├── mlflow/                            ← or points to DagsHub remote
├── README.md                          ← architecture diagram + benchmark results
└── docker-compose.yml
```

---

## 🐳 docker-compose.yml (Full Local Stack)

```yaml
services:
  zookeeper:
    image: confluentinc/cp-zookeeper:7.5.0

  kafka:
    image: confluentinc/cp-kafka:7.5.0
    depends_on: [zookeeper]

  kafdrop:                             # Kafka UI — visual topic browser
    image: obsidiandynamics/kafdrop
    ports: ["9000:9000"]

  postgres:
    image: postgres:16-alpine

  redis:
    image: redis:7-alpine

  mlflow:
    image: ghcr.io/mlflow/mlflow
    ports: ["5001:5001"]               # or point to DagsHub

  mock-service:
    build: ./services/mock-service
    scale: 20                          # 20 independent service instances
    environment:
      KAFKA_BROKER: kafka:9092

  ml-inference-consumer:
    build: ./pipeline
    command: python consumers/ml_inference_consumer.py

  archiver-consumer:
    build: ./pipeline
    command: python consumers/archiver_consumer.py

  threshold-alerter:
    build: ./pipeline
    command: python consumers/threshold_alerter.py

  api:
    build: ./api
    ports: ["8000:8000"]
    depends_on: [postgres, redis, kafka]

  frontend:
    build: ./frontend
    ports: ["3000:3000"]
```

---

## ☸️ Kubernetes Topology (Phase 4)

```
GKE Cluster (or Minikube)
│
├── Namespace: sentinelai
│
├── Deployments:
│   ├── api              (replicas: 2, HPA: 2-6 based on CPU)
│   ├── ml-consumer      (replicas: 2)
│   ├── archiver         (replicas: 1)
│   ├── alerter          (replicas: 1)
│   └── mock-service     (replicas: 20)
│
├── StatefulSets:
│   ├── kafka            (1 broker for dev, 3 for prod)
│   └── postgres         (1 replica + PVC)
│
├── Services:
│   ├── api-svc          (ClusterIP + Ingress)
│   └── kafka-svc        (ClusterIP)
│
└── Ingress:
    └── sentinelai.dev → api-svc:8000
```

---

## 🔬 A/B Testing Design

```
Every incoming metric event has a service_id.
hash(service_id) % 100 < 50  →  Model A (Isolation Forest)
hash(service_id) % 100 >= 50 →  Model B (LSTM)

Each result written to model_ab_results table:
  event_id | model_version | anomaly_score | inference_latency_ms | is_anomaly

/api/v1/ab-test/results returns:
{
  "model_a": { "precision": 0.91, "recall": 0.87, "avg_latency_ms": 4.2 },
  "model_b": { "precision": 0.94, "recall": 0.89, "avg_latency_ms": 11.7 }
}

Dashboard: side-by-side bar charts. Toggle to promote Model B to production.
```

---

## 🏋️ Load Testing Strategy

```
k6 load test (load-tests/k6_spike_test.js):

Phase 1 — Ramp up:  0 → 200 VUs over 30 seconds
Phase 2 — Sustain:  200 VUs for 60 seconds
Phase 3 — Spike:    200 → 500 VUs over 10 seconds
Phase 4 — Ramp down: 500 → 0 VUs over 20 seconds

Metrics to capture and put in README:
  Kafka peak throughput:    ~4,200 msgs/sec
  Consumer lag (avg):       ~12ms
  API p95 latency:          <50ms
  Anomaly detection e2e:    <200ms (event emitted → dashboard update)
  pytest coverage:          82%
```

---

## 💻 Free Compute Map (Final)

| Task | Where | Time | Cost |
|---|---|---|---|
| EDA notebook | Laptop / Colab free | 30 min | $0 |
| sklearn training (Isolation Forest, LOF) | Laptop CPU | 5 min | $0 |
| LSTM training (PyTorch) | **Colab T4 free** | ~45 min | $0 |
| DistilBERT fine-tuning | **Colab T4 free** | ~90 min | $0 |
| ONNX export + quantization | Colab CPU | 10 min | $0 |
| MLflow tracking | **DagsHub free** | — | $0 |
| Kafka + Postgres + Redis | **Local Docker** | — | $0 |
| API inference serving | **Modal free** ($30/mo) | — | $0 |
| Kubernetes (dev) | **Minikube** local | — | $0 |
| Kubernetes (prod demo) | **GCP $300 credits** | — | $0 |
| Frontend hosting | **Vercel free** | — | $0 |
| CI/CD | **GitHub Actions** 2K min/mo | — | $0 |
| **Total** | | | **$0** |

---

## 📋 ATS Keywords — What Each Component Covers

| Component | ML Keywords | SDE Keywords |
|---|---|---|
| Notebooks (EDA) | `Pandas`, `NumPy`, `Matplotlib`, `Seaborn`, `EDA`, `Feature Engineering` | — |
| sklearn models | `scikit-learn`, `Isolation Forest`, `One-Class SVM` | — |
| LSTM training | `PyTorch`, `Training from scratch`, `Sequence modeling` | — |
| HF fine-tuning | `Hugging Face`, `Transformers`, `DistilBERT`, `Fine-tuning`, `HF Trainer` | — |
| Optuna HPO | `Hyperparameter Tuning`, `Optuna` | — |
| ONNX export | `ONNX`, `Model optimization`, `Quantization` | — |
| MLflow | `MLflow`, `Experiment Tracking`, `Model Registry` | — |
| A/B testing | `A/B Testing` | `A/B Testing` |
| Kafka | — | `Apache Kafka`, `Message Queue`, `Event Streaming` |
| FastAPI | — | `REST API`, `OpenAPI`, `Swagger`, `WebSocket`, `FastAPI` |
| pytest | — | `pytest`, `Unit Testing`, `Integration Testing`, `TDD` |
| PostgreSQL + Redis | — | `PostgreSQL`, `Redis`, `Caching`, `Database Design` |
| Docker Compose | — | `Docker`, `Containerization` |
| Kubernetes | — | `Kubernetes`, `K8s`, `HPA`, `Container Orchestration` |
| GCP GKE | — | `GCP`, `Cloud Deployment`, `Google Cloud` |
| GitHub Actions | — | `CI/CD`, `GitHub Actions`, `DevOps` |
| k6 load test | — | `Load Testing`, `Performance Testing`, `Benchmarking` |

**Total new ATS keywords added: 30+**
**Projected ML score: 91/100 | SDE score: 93/100**

---

## 🔑 The 3 Lines That Justify Every Technology

> **Kafka**: *"Three independent consumers — ML inference, data archiver, and threshold alerter — consume the same telemetry stream at different speeds without coordination. Kafka's per-consumer offset tracking and 7-day event retention enables offline model retraining on historical data."*

> **Kubernetes**: *"The ML consumer and API are independently scalable — during a spike, only the API pods scale via HPA while the ML consumer processes the backlog from Kafka's buffer."*

> **HuggingFace**: *"DistilBERT was fine-tuned on 50K labeled log lines from the BGL supercomputer dataset to classify application log text as normal, timeout, memory_leak, or connection_error — replacing brittle regex-based log parsing."*

---

## 📅 Build Order (16 Weeks)

```
Week 1-2   → docker-compose, mock-service with psutil + logging, Kafka producer/consumer skeleton, first pytest tests
Week 3-4   → Feature engineering pipeline (Pandas/NumPy), EDA notebook (Colab), data archiver consumer
Week 5-6   → sklearn baseline training (Colab), MLflow setup on DagsHub, Optuna HPO
Week 7-8   → PyTorch LSTM training (Colab), ONNX export, inference engine with A/B routing
Week 9-10  → HuggingFace fine-tuning on BGL (Colab), log processor consumer, ONNX log classifier
Week 11-12 → FastAPI REST + WebSocket, Swagger UI, JWT auth, pytest to 80%+, GitHub Actions CI
Week 13-14 → React dashboard: metric charts, anomaly feed, A/B panel, log stream viewer
Week 15    → Kubernetes manifests, Minikube deploy, k6 load test, benchmark numbers
Week 16    → GCP GKE deploy (or polish Minikube demo), README with architecture + benchmarks, demo video
```
