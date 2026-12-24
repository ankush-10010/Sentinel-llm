# 🔍 SentinelAI — Domain, Compute & Constraints Breakdown

---

## 🌐 Part 1: What Are We Actually Building? (Domain Choices)

You're building an **anomaly detection platform** — the question is: anomalies in *what kind of data?*

Here are your 4 real choices:

---

### Option A — 🏦 Financial Transaction Fraud Detection
> *"Is this credit card transaction fraudulent?"*

**What the system does:**
- Ingests a stream of credit card transactions (amount, merchant, location, time, user history)
- Learns what "normal" spending looks like per user
- Flags anomalous transactions in real-time (e.g., ₹50K charge in Russia 3 min after ₹200 charge in Mumbai)

**Free Dataset:**
- [Kaggle Credit Card Fraud](https://www.kaggle.com/mlg-ulb/creditcardfraud) — 284K transactions, 492 frauds. Completely free, downloads in 1 min.

**Hugging Face fit:** ⚠️ Slightly forced — the standard dataset is purely tabular (no text). You'd need to synthetically generate transaction descriptions ("Overseas ATM withdrawal, unusual merchant") to fine-tune a text classifier.

**Industry relevance:** Stripe, Razorpay, Paytm, banks, fintech unicorns.

---

### Option B — 🖥️ AIOps: Server / Application Metrics Anomaly Detection ⭐ Recommended
> *"Is this server about to crash? Is this API latency spike an anomaly?"*

**What the system does:**
- Streams real-time system metrics: CPU %, memory usage, request latency, error rates, disk I/O
- Learns baseline behavior per service
- Alerts when a microservice starts behaving anomalously (memory leak, latency spike, traffic surge)
- Also parses **application error logs** using a fine-tuned NLP model to classify anomaly *type*

**Free Dataset:**
- [NASA SMAP/MSL](https://github.com/khundman/telemanom) — real NASA satellite/Mars Science Lab telemetry data. Free.
- [Yahoo Webscope S5](https://webscope.sandbox.yahoo.com/catalog.php?datatype=s&did=70) — server metric anomalies. Free.
- Or: **generate synthetic metrics yourself** using Python (most realistic for a live demo — your own FastAPI server generates real metrics).

**Hugging Face fit:** ✅ Perfect — parse real error log lines like:
```
[ERROR] Connection pool timeout after 30s. Retries: 3
[WARN]  Memory usage at 94%, GC pressure detected
```
Fine-tune `distilbert-base-uncased` to classify log lines → `{anomaly_type: "memory_leak" | "timeout" | "normal"}`. This is exactly what Datadog, New Relic, and PagerDuty's AI does.

**Industry relevance:** Every company with microservices — Google SRE, AWS, Flipkart, Swiggy, all FAANG-scale systems.

**Why this is the best choice:**
- The live demo tells itself — your own FastAPI server *is* the thing being monitored. Very meta and cool.
- Justifies Kafka perfectly (metrics stream every second naturally).
- Log parsing with HuggingFace is completely organic, not forced.
- Interviewers who are SDE-focused immediately understand the value.

---

### Option C — 📈 Stock Market Anomaly Detection
> *"Is this price movement an anomaly? Is there unusual trading volume?"*

**What the system does:**
- Streams live stock prices via Yahoo Finance API (free, real-time)
- Detects unusual price movements, volume spikes, flash crash patterns
- Correlates with news sentiment (fine-tune HF model on financial headlines)

**Free Dataset:**
- `yfinance` Python library — pulls live + historical data for free, forever.
- Financial news: [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID) on HuggingFace Hub, free.

**Hugging Face fit:** ✅ Very natural — fine-tune `ProsusAI/finbert` on financial news to get a sentiment score that feeds into the anomaly model as an additional feature.

**Industry relevance:** Hedge funds, trading desks, Zerodha, Groww, quantitative finance.

**Downside:** Can feel like stock prediction (which is seen as speculative). Be careful how you frame it on resume.

---

### Option D — 🏭 IoT Sensor / Industrial Anomaly Detection
> *"Is this industrial machine about to fail?"*

**What the system does:**
- Streams sensor readings: temperature, vibration, pressure from machines
- Detects pre-failure signatures (predictive maintenance)

**Free Dataset:**
- [SKAB](https://github.com/waico/SKAB) — Skoltech Anomaly Benchmark, free.
- [MIMII](https://zenodo.org/record/3384388) — industrial machine sound anomaly, free.

**Hugging Face fit:** ⚠️ Very forced. Hard to justify NLP fine-tuning here.

**Industry relevance:** Manufacturing, Siemens, GE, aerospace. Less relevant for typical SDE/ML intern roles.

---

### 🏆 Head-to-Head Comparison

| | Financial Fraud | **AIOps** ⭐ | Stock Market | IoT |
|---|---|---|---|---|
| HuggingFace fit | ⚠️ Forced | ✅ Natural | ✅ Natural | ❌ Forced |
| Free real-time data | ❌ Static Kaggle | ✅ Self-generated | ✅ Yahoo Finance | ❌ Limited |
| Kafka justification | ✅ | ✅ | ✅ | ⚠️ |
| Live demo wow factor | Medium | **High** | High | Low |
| Industry relevance | High | **Very High** | Medium | Medium |
| Resume impact | Good | **Best** | Good | Low |

---

## 💻 Part 2: Compute Map — What's Free, What's Not

### The Full Compute Breakdown

| Component | What It Runs | Free Option | Cost If Paid |
|---|---|---|---|
| **scikit-learn models** | CPU | Your laptop / Colab free | $0 |
| **LSTM/Transformer training** | GPU | **Google Colab T4** (free) | ~$0.35/hr (Colab Pro) |
| **HuggingFace fine-tuning** | GPU | **Colab T4 free** / Modal credits | $0 with credits |
| **Model inference serving** | CPU/GPU | **Modal free tier** ($30/mo) | $0.216/GPU-hr |
| **Kafka** | CPU | **Local Docker** / Confluent free (5GB/mo) | $0 |
| **PostgreSQL** | CPU | **Local Docker** / Supabase free | $0 |
| **Redis** | RAM | **Local Docker** / Upstash free (10K cmds/day) | $0 |
| **MLflow tracking** | CPU | **DagsHub** (free hosted MLflow) | $0 |
| **Kubernetes** | CPU/RAM | **Minikube** locally / GCP $300 credits | $0 |
| **Frontend hosting** | — | **Vercel** free tier | $0 |
| **CI/CD** | — | GitHub Actions (free 2000 min/mo) | $0 |

### 🟢 What runs 100% free forever
- scikit-learn training on laptop
- Kafka + Postgres + Redis via Docker locally
- MLflow on DagsHub (free forever)
- FastAPI locally
- React on Vercel (free forever)
- GitHub Actions CI/CD

### 🟡 Free with limits (watch these)
- **Google Colab free tier**: T4 GPU, ~12 hrs session, ~2-5 hrs GPU compute/day. **Will disconnect if idle.** Use `checkpointing` so you never lose training progress.
- **Modal free credits**: $30/month. At $0.000054/GPU-sec for T4, that's **~154 hours of T4 per month free**. More than enough for serving + occasional training runs.
- **Confluent Cloud Kafka**: 5GB/month free. Enough for dev/demo. Use local Docker during active development.
- **GCP free credits**: $300 one-time for new accounts. Enough to run GKE for the full 4 months if used carefully.
- **Supabase Postgres**: 500MB database, 2 projects free.

### Can you train entirely on free compute? ✅ YES

```
Training Plan:
─────────────────────────────────────────────────────
scikit-learn (Isolation Forest, One-Class SVM)
  → Run on your laptop. Done in 2-5 mins. ✅

PyTorch LSTM (time-series anomaly)
  → Google Colab free T4. ~45min training.
  → Save checkpoint to Google Drive.
  → Resume next session if disconnected. ✅

HuggingFace DistilBERT fine-tuning
  → Google Colab free T4. ~1-2 hrs for DistilBERT.
  → DistilBERT is small (66M params), fits easily on T4. ✅
  → Export to ONNX after training.

Inference serving
  → Modal free credits ($30/mo). Loads ONNX model.
  → T4 inference costs ~$0.0001 per request. Basically free. ✅
```

---

## ⚠️ Part 3: Honest Constraints You Need to Know

### 1. 💾 Your Laptop RAM
**Minimum comfortable: 8GB RAM | Ideal: 16GB**

Running simultaneously: Kafka + Zookeeper + Postgres + Redis + FastAPI + React dev server = ~3-4GB RAM just for infrastructure. If you have 8GB, you'll feel it. On 16GB, it's smooth.

**Workaround if <8GB**: Use Confluent Cloud (free) instead of local Kafka, and Supabase instead of local Postgres. Then only Redis runs locally.

---

### 2. 🔁 Colab Session Disconnects
Free Colab kicks you out after ~90 min idle or ~12 hrs total. You **cannot** leave training running overnight on free Colab.

**Workaround**:
- Always checkpoint model weights every N epochs to Google Drive.
- DistilBERT fine-tuning finishes in 1-2 hours — do it in one sitting.
- For LSTM: checkpoint every epoch.

---

### 3. 📝 HuggingFace Fine-tuning Needs Text Data
For **Financial Fraud** domain: The Kaggle dataset has NO text — just numbers. You'd need to template-generate text descriptions from the tabular fields. It's doable but adds work.

For **AIOps domain**: Error log lines ARE natural text. Completely authentic fine-tuning. This is another reason AIOps is the better domain.

---

### 4. 🐋 Kubernetes is Resource-Heavy Locally
Minikube alone needs ~4GB RAM and 2 CPUs reserved. Combine that with your other Docker services and it's a lot.

**Realistic strategy**: 
- Weeks 1-12: Just use Docker Compose. Kubernetes is NOT needed yet.
- Weeks 13-16: Switch to Minikube or use GCP $300 credits for a real GKE cluster.
- **Kubernetes is the last thing you add**, not the first.

---

### 5. 📅 IIT Coursework vs Project Time
You have midsems, endsems, assignments. 4 months on paper ≠ 4 months of coding.

**Realistic allocation**: ~15-20 hrs/week on the project = 240-320 hours total.
This is enough — but Phase 4 (K8s + full cloud) might get compressed. That's fine. Even stopping at Phase 3 gives you 90% of the ATS keywords.

---

### 6. 💳 Modal Credits Expiry
Modal's $30/month credits reset monthly and **don't accumulate**. Don't save up — use them for serving each month. The platform is free for students essentially.

---

## 🎯 My Final Recommendation

**Build Option B: AIOps Anomaly Detection**
**Data**: Your own FastAPI server's metrics (self-generated) + NASA SMAP dataset for training.
**Compute**: Colab (training) + Modal (serving) + Local Docker (infrastructure).
**Cost**: $0 total. Entirely free.

The killer demo: *your FastAPI server monitors itself.* You inject a synthetic anomaly (sleep a thread to spike latency), and the dashboard lights up in real-time. That's a 10-second demo that makes any interviewer's eyes widen.
