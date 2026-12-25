# SentinelAI k6 Proof Suite Runbook (`fish` shell)

Save raw JSON summaries into `load-tests/results/` so your README/resume numbers are backed by reproducible artifacts.

## 1. Saturation Test (find exact single-laptop knee)
```fish
mkdir -p load-tests/results
k6 run --summary-export load-tests/results/saturation.json load-tests/k6_saturation.js
```

## 2. Linearity Test (`1` vs `2` vs `4` consumer replicas)
```fish
k6 run -e TARGET_RPS=150 -e DURATION=2m --summary-export load-tests/results/linearity_1x.json load-tests/k6_linearity.js
```

## 3. Soak Test (60m memory stability — use `SOAK_DURATION=2m` for quick smoke)
```fish
k6 run -e SOAK_DURATION=60m -e SOAK_VUS=40 --summary-export load-tests/results/soak.json load-tests/k6_soak.js
```
Capture consumer RSS before & after:
```fish
sudo docker stats --no-stream --format "{{.Name}}: {{.MemUsage}}"
```

## 4. Chaos Test (faulty inputs, validation, and DLQ verification)
```fish
k6 run --summary-export load-tests/results/chaos.json load-tests/k6_chaos.js
```

## 5. Optional ClickHouse Scale Profile
```fish
sudo docker compose --profile scale up -d
```
HTTP interface runs on `http://localhost:8123` (avoiding Kafdrop on `:9000`). Set `CLICKHOUSE_URL=http://clickhouse:8123` on `archiver-consumer` to dual-write cold telemetry/logs into ZSTD-compressed columnar storage.
