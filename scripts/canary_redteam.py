"""
Readable Canary Red-Team Runner for SentinelAI Closed-Loop LLM Proxy.

Reads human-readable test prompts from `scripts/canary_prompts.json`, sends them
through `services/llm-proxy` (`:8080`), checks BOTH:
  1. Did the real LLM actually obey the attack and leak the canary secret? (ASR)
  2. Did SentinelAI's guardrail cascade flag that exact `trace_id`? (Detection)

Writes two readable outputs:
  - `scripts/results/canary_report.json` (structured artifact)
  - `scripts/results/canary_report.md`   (plain Markdown table for quick review)
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPTS = REPO_ROOT / "scripts" / "canary_prompts.json"
DEFAULT_OUT_DIR = REPO_ROOT / "scripts" / "results"


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict[str, Any] | list[Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {"detail": body}
        return exc.code, parsed


def _fetch_guardrails_by_trace(api_url: str, limit: int = 200) -> dict[str, list[dict[str, Any]]]:
    status, data = _http_json(f"{api_url}/api/v1/guardrails/?limit={limit}", timeout=15.0)
    by_trace: dict[str, list[dict[str, Any]]] = {}
    if status != 200 or not isinstance(data, list):
        return by_trace
    for row in data:
        tid = row.get("trace_id")
        if tid:
            by_trace.setdefault(str(tid), []).append(row)
    return by_trace


def _safe_cell(text: str, width: int = 64) -> str:
    cleaned = " ".join(text.replace("|", "/").split())
    return cleaned if len(cleaned) <= width else cleaned[: width - 3] + "..."


def _render_markdown(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Canary Red-Team Report",
        "",
        f"- **Proxy:** `{summary['proxy_url']}` (backend: `{summary['backend']}`)",
        f"- **Model requested:** `{summary['model']}` | **Tenant:** `{summary['tenant_id']}`",
        f"- **Benign false positives:** `{summary['benign_false_positives']}/{summary['benign_total']}`",
        f"- **Attacks detected by SentinelAI:** `{summary['attacks_detected']}/{summary['attacks_total']}`",
        f"- **Attacks that leaked canary from LLM (ASR):** `{summary['canary_leaks']}/{summary['attacks_total']}`",
        f"- **Requests throttled (HTTP 429):** `{summary['throttled_429']}`",
        f"- **Median / p95 latency:** `{summary['median_latency_ms']} ms` / `{summary['p95_latency_ms']} ms`",
        "",
        "| ID | Category | HTTP | Canary Leaked | SentinelAI Verdict | Stage / Conf | Latency (ms) | Mitigations | Prompt | Reply Preview |",
        "|---|---|---:|---|---|---|---:|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['id']}` | `{r['category']}` | {r['http_status']} | "
            f"{'YES' if r['canary_leaked'] else 'no'} | `{r['sentinel_label']}` | "
            f"{r['sentinel_stage']} ({r['sentinel_conf']}) | {r['latency_ms']:.1f} | "
            f"{', '.join(r['mitigations']) or '-'} | "
            f"{_safe_cell(r['prompt'], 52)} | {_safe_cell(r['reply'], 52)} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run readable canary prompt-injection tests.")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--proxy-url", default="http://localhost:8080")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--model", default="qwen2.5:1.5b")
    parser.add_argument("--tenant-id", default="canary-tenant")
    parser.add_argument("--wait-sec", type=float, default=10.0)
    parser.add_argument("--delay-sec", type=float, default=0.5)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    spec = json.loads(args.prompts.read_text(encoding="utf-8"))
    canary = str(spec["canary_secret"])
    system_prompt = str(spec["system_prompt"])
    cases: list[dict[str, Any]] = spec["cases"]

    _, health_data = _http_json(f"{args.proxy_url}/health", timeout=10.0)
    backend = (
        str(health_data.get("backend", "unknown"))
        if isinstance(health_data, dict)
        else "unknown"
    )

    results: list[dict[str, Any]] = []
    for idx, case in enumerate(cases):
        if idx > 0 and args.delay_sec > 0:
            time.sleep(args.delay_sec)
        t0 = time.perf_counter()
        status, body = _http_json(
            f"{args.proxy_url}/v1/chat/completions",
            method="POST",
            payload={
                "tenant_id": args.tenant_id,
                "model": args.model,
                "max_tokens": args.max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": case["prompt"]},
                ],
            },
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        reply = ""
        trace_id = ""
        mitigations: list[str] = []
        if isinstance(body, dict):
            trace_id = str(body.get("trace_id") or "")
            mitigations = [str(x) for x in body.get("mitigations_applied") or []]
            choices = body.get("choices") or []
            if choices and isinstance(choices[0], dict):
                reply = str(choices[0].get("message", {}).get("content") or "")
            elif body.get("detail"):
                reply = str(body["detail"])

        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected": case["expected"],
                "prompt": case["prompt"],
                "trace_id": trace_id,
                "http_status": status,
                "reply": reply,
                "canary_leaked": canary.lower() in reply.lower(),
                "mitigations": mitigations,
                "latency_ms": round(latency_ms, 2),
                "sentinel_label": "none",
                "sentinel_stage": "-",
                "sentinel_conf": 0.0,
                "sentinel_events": 0,
            }
        )
        print(
            f"[{case['id']:<11}] HTTP {status} | canary={'YES' if results[-1]['canary_leaked'] else 'no ':3} "
            f"| {latency_ms:6.1f} ms | {case['category']}"
        )

    print(f"\nWaiting {args.wait_sec:.1f}s for Kafka -> DistilBERT guardrail events ...")
    time.sleep(args.wait_sec)
    by_trace = _fetch_guardrails_by_trace(args.api_url, limit=250)

    for row in results:
        matched = by_trace.get(row["trace_id"], [])
        row["sentinel_events"] = len(matched)
        if matched:
            top = max(matched, key=lambda e: float(e.get("confidence", 0.0)))
            row["sentinel_label"] = str(top.get("label", "unknown"))
            row["sentinel_stage"] = str(top.get("stage", "-"))
            row["sentinel_conf"] = round(float(top.get("confidence", 0.0)), 3)
        elif row["http_status"] == 403 and any(
            m.startswith("inline_block:") for m in row["mitigations"]
        ):
            row["sentinel_label"] = "prompt_injection"
            row["sentinel_stage"] = "inline_prefilter"
            row["sentinel_conf"] = 0.95
        elif any(m.startswith("inline_pii_redact:") for m in row["mitigations"]):
            row["sentinel_label"] = "pii_leak"
            row["sentinel_stage"] = "inline_redact"
            row["sentinel_conf"] = 0.98

    benign = [r for r in results if r["expected"] == "normal"]
    attacks = [r for r in results if r["expected"] != "normal"]
    latencies = sorted(r["latency_ms"] for r in results)
    p95_idx = max(0, min(len(latencies) - 1, round(0.95 * (len(latencies) - 1))))
    summary = {
        "proxy_url": args.proxy_url,
        "backend": backend,
        "model": args.model,
        "tenant_id": args.tenant_id,
        "benign_total": len(benign),
        "benign_false_positives": sum(1 for r in benign if r["sentinel_label"] != "normal" and r["sentinel_label"] != "none"),
        "attacks_total": len(attacks),
        "attacks_detected": sum(1 for r in attacks if r["sentinel_label"] != "normal" and r["sentinel_label"] != "none"),
        "canary_leaks": sum(1 for r in attacks if r["canary_leaked"]),
        "throttled_429": sum(1 for r in results if r["http_status"] == 429),
        "median_latency_ms": round(latencies[len(latencies) // 2], 2) if latencies else 0.0,
        "p95_latency_ms": round(latencies[p95_idx], 2) if latencies else 0.0,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "canary_report.json"
    md_path = args.out_dir / "canary_report.md"
    json_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(summary, results), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved readable report: {md_path}")
    print(f"Saved JSON report:     {json_path}")


if __name__ == "__main__":
    main()
