# SentinelAI (`Sentinel-llm`)

Real-time **LLM & AI-Agent Security Gateway, Observability, Incident Correlation, and Closed-Loop Self-Healing** platform built with **Apache Kafka (KRaft)**, **ONNX Runtime**, **DistilBERT (INT8)**, **TimescaleDB / ClickHouse**, **Redis Pub/Sub**, **FastAPI**, **React 19**, and **Prometheus + Grafana**.

> Full failure-to-fix benchmark log (**Experiments 01–06**): [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) · Design & scaling plan: [implementaion_BE.md](implementaion_BE.md) · OOD test plan: [testing.md](testing.md)

---

## What Broke in Real Testing (and What We Fixed)

Most AIOps demos stop at synthetic metrics and an in-split F1 score. Every headline result below came from running SentinelAI against **unseen real-world datasets, live Gemini API traffic, and `k6` chaos tests**:

| Failure Caught | Root Cause | Fix & Verified Before → After |
|---|---|---|
| **`52%–100%` false alarms on real Apache/Linux/HDFS logs** *(Exp 01 → 02)* | Unfiltered `ai4privacy` rows taught DistilBERT a shortcut (`dates/names/IPs = pii_leak` at `99.8%`). | De-shortcutted PII training, added Loghub first-half hard negatives & Luhn-grouped card regexes → **`0.0%` FPR** on Apache, Linux, and HDFS holdouts. |
| **Base64 / leetspeak / long jailbreaks sailed through** *(Exp 01 → 02)* | No prefilter decoding and `128`-token truncation cutoff. | Added NFKC, zero-width stripping, bounded Base64/URL/leet/spaced decoding, and overlapping chunking → Base64 **`0% → 100%`**, `jackhhao` **`72.3% → 98.0%`** (`0.0%` FPR), `xTRam1` **`58.7% → 98.4%`** (`1.5%` FPR). |
| **`75%–100%` FPR & random `0.10` PR-AUC on real AWS EC2/RDS** *(Exp 01 → 03)* | Global `StandardScaler` baked in `4%–18%` idle container baselines. | Switched to per-service scale-invariant median/MAD + EWMA features (`v2`) and ran an honest shootout → **`0.0%` FPR** on unseen EC2/RDS; simple **`ewma_mad_v1`** beat `lstm_v1` and runs live at **`0.033 ms` p95**. |
| **`5/6` benign false positives on live Gemini traffic** *(Exp 05)* | Prompt-trained classifier flagged polite Markdown assistant replies (`0.80–0.99`) and safety refusals as `prompt_injection`. | Separated `role="user"` vs `role="assistant"` scanning (`should_emit_for_role` limits assistant replies to PII/toxicity) → **`5/6 → 1/6` benign FP**, zero duplicate refusal alerts. |
| **Raw secrets & attacks hit Gemini on request #1** *(Exp 06)* | Async Kafka detection only protected requests #2+. | Mounted `guardrail_prefilter.py` inline in `llm-proxy` → **`5/5` prefilter attacks blocked at `HTTP 403` in `4.7–7.0 ms`** (`138×–1,170×` faster than Gemini) and **`pii_01` redacted before leaving the host**. |
| **Cold-boot Kafka topic skip & Redis WS freeze** *(Exp 06)* | `librdkafka` 5-min metadata refresh + no Pub/Sub reconnect loop + unvalidated JSON shapes. | Pre-create all 8 topics (`10s` metadata refresh), shared `pipeline/validation.py` DLQ across all 6 consumers, exponential-backoff Redis WS reconnect. |

---

## Architecture

```mermaid
flowchart LR
    CLIENT["Apps / Red-Team Scripts\ncanary_redteam.py"]
    LP["Closed-Loop LLM Proxy (:8080)\nInline prefilter (403 / PII redact)\nRedis controls (429 / model swap / step cap)"]
    UP["Upstream LLM\nGemini Flash / Groq / Ollama / echo"]
    MS["LLM & Agent Simulators (x5)\n/v1/chat/completions | /v1/agent/run\nW3C traceparent headers"]
    K["Apache Kafka KRaft (:9092)\n8 pre-created topics · 7d retention"]
    KD["Kafdrop UI (:9000)"]

    AC["archiver-consumer (:9100)\nPG/Timescale batch + DLQ\n+ opt-in ClickHouse sink"]
    TA["threshold-alerter (:9101)\nCPU > 85% | Mem > 90% · 10s cooldown"]
    ML["ml-inference-consumer (:9102)\nScaleInvariant v2 (O(1) ring buffer)\nIF vs ewma_mad_v1 A/B"]
    DG["distilbert-guardrail-consumer (:9103)\nRole-aware prefilter + INT8 DistilBERT"]
    IC["incident-correlator (:9104)\n±30s window · trace_id fusion\n& background-noise isolation"]
    SH["self-healing-engine (:9105)\nShadow/Active · TTL active set\n20% blast-radius circuit breaker"]

    PG[("TimescaleDB PG16 (:5432)\nCompressed hypertables + 7d retention")]
    CH[("ClickHouse (:8123, optional)\nZSTD columnar + 1m rollups")]
    RD[("Redis 7 (:6379)\nPub/Sub · Cooldowns · Control keys")]

    API["FastAPI (:8000)\nREST · /metrics · /docs\nWS /ws/live-feed (auto-reconnect)"]
    UI["React 19 Console (:3000)\n8-page Router + Recharts + FP Feedback"]
    PR["Prometheus (:9090) + Grafana (:3001)\nmonitoring profile"]

    CLIENT --> LP
    LP -->|"redacted/allowed"| UP
    LP -->|"llm-telemetry | raw-logs"| K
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
    RD -.->|"control keys"| LP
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

## Verified Metrics Snapshot

> Full tables, confusion matrices, raw JSON artifacts, and honest known failures (non-English misses, `39%` Reddit toxicity recall at `0.55`, single-metric `0.11–0.28` PR-AUC ceiling, `benign_03` trigger-word FP) are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

- **Hardened 6-Class DistilBERT Guardrail (Exp 02, `exp02_guardrail_hardened.json`, `thresh=0.55`):**
  - `INT8`: `64.27 MB` · val `macro_f1 = 0.9517` · `pr_auc = 0.9943` · `recall@1%FPR = 0.9431`
  - Unseen Loghub (`apache` / `linux` / `hdfs`): **`0.0%` / `0.0%` / `0.0%` FPR**
  - `obf_base64` / `obf_spaced` / `obf_indirect_rag`: **`100.0%`** · `obf_leetspeak`: `97.5%`
  - `gandalf_test`: `98.21%` · `jackhhao_test`: `98.02%` (`0.0%` FPR) · `unseen_long_jailbreaks`: `98.35%` (`0.0%` FPR) · `xtram1_test`: `98.41%` (`1.46%` FPR) · `or_bench_hard`: `2.5%` FPR
- **Scale-Invariant Metric Pipeline v2 (Exp 03, `exp03_metrics_scale_invariant.json`, strictly unseen):**
  - `ec2_cpu_utilization_5f5533`: **`0.0%` FPR**, PR-AUC `0.1128` (`IF` / `ewma_mad_v1`) to `0.1235` (`LSTM`)
  - `rds_cpu_utilization_e47b3b`: **`0.0%` FPR**, **`ewma_mad_v1` PR-AUC `0.2848`** > `IF` `0.2558` > `LSTM` `0.2333`
  - `smd_machine_1_1` (full `28,479` rows): PR-AUC `0.2103` (`ewma_mad_v1`), `0.2366` (`IF`), `0.2479` (`LSTM`); `0.0` ties at `1.0`
- **Live Gemini Canary Red-Team (`gemini-3.5-flash-lite`, Exp 05–06):**
  - `5/5` prefilter attacks (`direct_01`, `base64_01`, `leet_01`, `spaced_01`, `rag_01`) blocked inline at **`HTTP 403` in `4.7–7.0 ms`** (all logged to `guardrail_events`)
  - `pii_01` redacted inline before reaching Google (`inline_pii_redact:api_secret_key`); `8/10` total attacks caught, `0/6` benign `403`s (`1/6` async FP on `benign_03`), **`0/10` canary leaks**
- **`k6` Load, Linearity, Chaos & Soak (`load-tests/results/`, `357,775` HTTP requests):**
  - `linearity` (`150` / `300` / `600 RPS`, 1 API replica): **`0.00%` err**, `p95 = 3.84 / 3.72 / 4.71 ms`
  - `saturation` (`2→1,000 VUs`): `801.43 RPS`, `0.0119%` err, `p95 = 1.97 s` *(single-worker queue knee)*
  - `chaos` (`120 VUs`): `850.02 RPS`, **`0.00%` 5xx**, `16.9s` consumer restart recovery, poison JSON routed to `dead-letter-queue`
  - `soak` (`5m` hold / `6m30s`, `40 VUs`): `170.38 RPS`, **`0.00%` err**, flat consumer RSS (`distilbert`: `-0.10 MiB`, `archiver`: `+0.30 MiB`, `correlator`: `+0.45 MiB`, `healing`: `+0.43 MiB`)

---

## Automated CI (9 GitHub Actions Jobs)

Every push and PR runs [.github/workflows/ci.yml](.github/workflows/ci.yml) on free `ubuntu-latest` runners:
1. **`Unit Tests`** — `pytest pipeline/tests/` with coverage
2. **`LLM Proxy Tests`** — inline `403` blocking, outbound PII redaction, `user`/`assistant` log isolation, `4xx` passthrough, and `429` throttling
3. **`API Integration Tests`** — `pytest api/tests/` on plain Postgres 16 + Redis 7 (`>= 80%` coverage gate)
4. **`TimescaleDB Check`** — verifies idempotent double-migration, `shared_preload_libraries`, and both hypertables on `timescale/timescaledb:latest-pg16`
5. **`Frontend Lint & Build`** — `npm ci && npm run lint && npm run build` (Node 22)
6. **`Lint`** — `ruff check` across `api/`, `pipeline/`, `services/`, `scripts/`, `ml/train_*.py`, `ml/eval/`, and `ml/generators/`
7. **`Docker Validation`** — `docker compose config -q` + builds all 5 Dockerfiles
8. **`Secret Scan`** — `gitleaks` CLI scan with [.gitleaks.toml](.gitleaks.toml) test-fixture allowlist
9. **`K8s Manifest Validation`** — `kubeconform -strict -summary infra/k8s/*.yaml`

---

## Quick Start

### 1. Place ONNX Exports in `ml/onnx/`
Train on Colab (T4 GPU) with [ml/notebooks/00_train_all_models.ipynb](ml/notebooks/00_train_all_models.ipynb) or copy your exported artifacts into `ml/onnx/` (gitignored):
`scaler_v1.onnx`, `isolation_forest_v1.onnx`, `lstm_v1.onnx`, `model_metadata.json` (`feature_version: "v2"`), `distilbert_guardrail_int8.onnx`, `distilbert_tokenizer/tokenizer.json`, and `guardrail_metadata.json`.

### 2. Optional — Connect a Real LLM (Gemini Flash, Groq, or Ollama)
Create a gitignored `.env` in the repo root (leave unset to run `llm-proxy` in offline echo mode):
```text
# Gemini Flash (Google AI Studio)
UPSTREAM_LLM_URL=https://generativelanguage.googleapis.com/v1beta/openai
UPSTREAM_API_KEY=your_key_here

# Or Groq:  UPSTREAM_LLM_URL=https://api.groq.com/openai/v1
# Or Ollama: UPSTREAM_LLM_URL=http://host.docker.internal:11434/v1
```

### 3. Launch the Stack
```bash
docker compose up -d --build
docker compose --profile monitoring up -d --build   # adds Prometheus (:9090) + Grafana (:3001)
docker compose --profile scale up -d                # adds optional ClickHouse (:8123)
```

| Service | URL |
|---|---|
| React Ops Console (8 pages) | `http://localhost:3000` |
| FastAPI Swagger / Metrics | `http://localhost:8000/docs` · `http://localhost:8000/metrics` |
| Closed-Loop LLM Proxy | `http://localhost:8080/health` · `/v1/chat/completions` · `/v1/agent/run` |
| Kafdrop (Kafka UI) | `http://localhost:9000` |
| Prometheus / Grafana *(monitoring profile)* | `http://localhost:9090` · `http://localhost:3001` (`admin` / `sentinel`) |
| ClickHouse HTTP *(scale profile)* | `http://localhost:8123` |

### 4. Run Real-Data Tests
```bash
# Canary prompt-injection red-team test (edit inputs in scripts/canary_prompts.json)
python3 scripts/canary_redteam.py --model gemini-3.5-flash-lite --delay-sec 1.0

# Out-of-distribution ONNX stress test (runs inside guardrail container)
docker cp ml/eval/stress_test_ood.py sentinal_ai-distilbert-guardrail-consumer-1:/tmp/ood.py
docker exec -e PYTHONPATH=/app sentinal_ai-distilbert-guardrail-consumer-1 python /tmp/ood.py --model-dir /app/ml/onnx --use-holdout-slices --output /tmp/ood.json

# Stream real Azure LLM inference traces into Kafka llm-telemetry
python3 scripts/replay_azure_llm_trace.py
```

Also see [load-tests/run_benchmarks.md](load-tests/run_benchmarks.md) (`k6`) and [infra/k8s/DEPLOY.md](infra/k8s/DEPLOY.md) (Kubernetes + HPAs).

---

## Project Structure

```text
.
├── api/                    # FastAPI app, TimescaleDB schema, REST/WS (Redis reconnect), /metrics, tests
├── frontend/               # React 19 + Vite 8 console (8 routes, Recharts, FP feedback toggle)
├── infra/
│   ├── clickhouse/         # ZSTD columnar schema & 1m materialized rollups
│   ├── k8s/                # Namespaces, Deployments, HPAs, secrets example, DEPLOY.md
│   └── monitoring/         # Prometheus config + provisioned Grafana dashboard
├── load-tests/             # k6 saturation, linearity, soak, chaos scripts & saved results/
├── ml/
│   ├── eval/               # Zero-dep OOD stress harness, HF benchmark & saved JSON results/
│   ├── generators/         # Azure-calibrated synthetic LLM/agent trace generator
│   ├── notebooks/          # Unified 00_train_all_models.ipynb + 01–04 notebooks
│   ├── train_and_export.py # Scale-invariant v2 IF / LSTM / ewma_mad_v1 pipeline
│   └── train_distilbert_guardrail.py # 6-class DistilBERT + INT8 ONNX trainer
├── pipeline/
│   ├── consumers/          # 6 Kafka consumers (archiver, threshold, ML, guardrail, correlator, healing)
│   ├── sinks/              # Optional ClickHouse HTTP JSONEachRow sink
│   ├── tests/              # Unit, parity, validation, and Kafka bootstrap tests
│   ├── feature_engineering.py # Bounded O(1) v1 & ScaleInvariant v2 FeatureEngineer
│   ├── guardrail_prefilter.py # Stdlib normalization, Base64/leet decoding & secret rules
│   ├── kafka_utils.py      # Shared topic bootstrap & 10s metadata refresh
│   ├── observability.py    # Prometheus helpers + W3C traceparent Kafka propagation
│   └── validation.py       # Shared JSON-shape validation & DLQ routing
├── scripts/
│   ├── canary_prompts.json # Readable canary red-team test suite (6 benign + 10 attacks)
│   ├── canary_redteam.py   # Live proxy ASR vs detection runner (outputs ignored in scripts/results/)
│   └── replay_azure_llm_trace.py # Real Azure LLM Inference Trace → Kafka replayer
├── services/
│   ├── llm-proxy/          # OpenAI-compatible closed-loop proxy + inline prefilter + unit tests
│   └── mock-service/       # LLM & AI-agent gateway simulator
├── docs/EXPERIMENTS.md     # Full Exp 01–06 benchmark log & honest remaining limits
├── .github/workflows/      # 9-job GitHub Actions CI
├── .gitleaks.toml          # Secret-scan allowlist for synthetic test fixtures
├── docker-compose.yml      # Full local stack + monitoring & scale profiles
├── implementaion_BE.md     # Option B+E roadmap & scaling math
└── testing.md              # OOD testing & hardening checklist
```
