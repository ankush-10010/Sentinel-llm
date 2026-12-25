"""
Optional ClickHouse HTTP Sink Adapter (`JSONEachRow`).

Uses Python's stdlib `urllib.request` so the `pipeline` Docker image needs no
extra native drivers. Completely disabled unless `CLICKHOUSE_URL` is configured.
"""
from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)


def _fmt_ts(raw_ts: Any) -> str:
    if isinstance(raw_ts, (int, float)):
        dt = datetime.fromtimestamp(float(raw_ts), tz=UTC)
    elif isinstance(raw_ts, str):
        try:
            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        except ValueError:
            dt = datetime.now(tz=UTC)
    else:
        dt = datetime.now(tz=UTC)
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def format_json_each_row(table: str, rows: list[dict[str, Any]]) -> bytes:
    """Serialize metric, log, or LLM telemetry rows into ClickHouse JSONEachRow bytes."""
    lines: list[str] = []
    for row in rows:
        if table == "metrics_history":
            payload: dict[str, Any] = {
                "service_id": str(row.get("service_id", "")),
                "timestamp": _fmt_ts(row.get("timestamp")),
                "cpu_percent": float(row.get("cpu_percent") or 0.0),
                "memory_percent": float(row.get("memory_percent") or 0.0),
                "memory_mb": float(row.get("memory_mb") or 0.0),
                "host_cpu_percent": float(row.get("host_cpu_percent") or 0.0),
                "host_memory_percent": float(row.get("host_memory_percent") or 0.0),
                "num_threads": int(row.get("num_threads") or 0),
            }
        elif table == "logs_history":
            payload = {
                "service_id": str(row.get("service_id", "")),
                "timestamp": _fmt_ts(row.get("timestamp")),
                "level": str(row.get("level") or "INFO"),
                "log_line": str(row.get("log_line") or ""),
                "true_label": str(row.get("true_label") or ""),
                "trace_id": str(row.get("trace_id") or ""),
                "tenant_id": str(row.get("tenant_id") or ""),
            }
        else:
            payload = {
                "service_id": str(row.get("service_id", "")),
                "tenant_id": str(row.get("tenant_id") or "unknown"),
                "trace_id": str(row.get("trace_id") or ""),
                "timestamp": _fmt_ts(row.get("timestamp")),
                "model_name": str(row.get("model_name") or "unknown"),
                "endpoint": str(row.get("endpoint") or "/v1/chat/completions"),
                "ttft_ms": float(row.get("ttft_ms") or 0.0),
                "tpot_ms": float(row.get("tpot_ms") or 0.0),
                "tokens_in": int(row.get("tokens_in") or 0),
                "tokens_out": int(row.get("tokens_out") or 0),
                "context_fill_pct": float(row.get("context_fill_pct") or 0.0),
                "cost_usd": float(row.get("cost_usd") or 0.0),
                "tool_calls": int(row.get("tool_calls") or 0),
                "loop_depth": int(row.get("loop_depth") or 0),
                "status": str(row.get("status") or "ok"),
                "true_label": str(row.get("true_label") or ""),
            }
        lines.append(json.dumps(payload))
    return ("\n".join(lines) + "\n").encode("utf-8")


class ClickHouseSink:
    """Opt-in async HTTP batch writer targeting ClickHouse `JSONEachRow`."""

    def __init__(
        self,
        base_url: str | None,
        database: str = "sentinelai",
        timeout_sec: float = 3.0,
    ) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.database = database
        self.timeout_sec = timeout_sec

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def _post_sync(self, table: str, rows: list[dict[str, Any]]) -> bool:
        query = urllib.parse.urlencode(
            {"query": f"INSERT INTO {self.database}.{table} FORMAT JSONEachRow"}
        )
        req = urllib.request.Request(
            f"{self.base_url}/?{query}",
            data=format_json_each_row(table, rows),
            headers={"Content-Type": "application/x-ndjson"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return 200 <= resp.status < 300
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning(f"ClickHouse insert into {table} failed: {exc}")
            return False

    async def write_batches(
        self,
        metric_batch: list[dict[str, Any]],
        log_batch: list[dict[str, Any]],
        llm_batch: list[dict[str, Any]],
    ) -> None:
        if not self.enabled:
            return
        tasks = []
        if metric_batch:
            tasks.append(asyncio.to_thread(self._post_sync, "metrics_history", metric_batch))
        if log_batch:
            tasks.append(asyncio.to_thread(self._post_sync, "logs_history", log_batch))
        if llm_batch:
            tasks.append(asyncio.to_thread(self._post_sync, "llm_telemetry", llm_batch))
        if tasks:
            await asyncio.gather(*tasks)
