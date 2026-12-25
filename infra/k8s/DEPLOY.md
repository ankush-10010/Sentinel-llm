# SentinelAI Kubernetes & Free Cloud Showcase Guide

## 1. Local Minikube Validation

```fish
minikube start --cpus=4 --memory=6144
minikube addons enable metrics-server

kubectl apply -f infra/k8s/namespace.yaml
kubectl apply -f infra/k8s/configmap.yaml
cp infra/k8s/secrets.example.yaml infra/k8s/secrets.yaml
# Edit infra/k8s/secrets.yaml with real values before applying:
kubectl apply -f infra/k8s/secrets.yaml
kubectl apply -f infra/k8s/pvc-onnx.yaml
kubectl apply -f infra/k8s/api.yaml
kubectl apply -f infra/k8s/consumers.yaml
kubectl apply -f infra/k8s/frontend.yaml

kubectl -n sentinelai get pods,hpa
```

> Note: `sentinelai-onnx-pvc` expects your exported `ml/onnx/` artifacts (`scaler_v1.onnx`, `isolation_forest_v1.onnx`, `lstm_v1.onnx`, `model_metadata.json`, `distilbert_guardrail_int8.onnx`, `distilbert_tokenizer/`). On single-node Minikube, switch `ReadOnlyMany` to `ReadWriteOnce` if your default StorageClass only supports `RWO`.

## 2. Free / Low-Cost Cloud Showcase Path

- **Frontend (`frontend/`):** Deploy to Vercel Free Tier (`VITE_API_URL=https://<api-host>`, `VITE_WS_URL=wss://<api-host>`).
- **Backend + Pipeline + Kafka KRaft + TimescaleDB + Redis:**
  - Option A: **Oracle Cloud Always-Free ARM/VM** (running `docker compose --profile monitoring up -d`).
  - Option B: **GCP `$300` Free Trial Credits** (GKE Autopilot or Compute Engine VM using the manifests in `infra/k8s/`).
- **Models & Experiment Artifacts:** Download `SentinalAI_models/` from Google Drive or host ONNX binaries on HuggingFace Hub / DagsHub MLflow (kept out of git).
