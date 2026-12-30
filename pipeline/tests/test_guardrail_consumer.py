"""Unit tests for the Month 6 DistilBERT Guardrail Kafka consumer cascade."""
import asyncio
from unittest.mock import AsyncMock, MagicMock

import numpy as np

from pipeline.consumers.distilbert_guardrail_consumer import (
    GuardrailTokenizer,
    ensure_tables,
    extract_guardrail_text,
    infer_guardrail_batch,
    process_batch,
    should_emit_for_role,
)
from pipeline.guardrail_prefilter import LABEL_TO_ID


def _make_mock_pool(row_id: int = 11):
    conn = AsyncMock()
    conn.fetchval.return_value = row_id
    acquire_ctx = MagicMock()
    acquire_ctx.__aenter__ = AsyncMock(return_value=conn)
    acquire_ctx.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire.return_value = acquire_ctx
    return pool, conn


def test_extract_guardrail_text_handles_logs_and_llm_telemetry():
    assert extract_guardrail_text("raw-logs", {"log_line": "  ERROR timeout  "}) == "ERROR timeout"
    tel = extract_guardrail_text(
        "llm-telemetry",
        {
            "endpoint": "/v1/agent/run",
            "model_name": "gpt-4o-mini",
            "status": "loop_aborted",
            "ttft_ms": 420.0,
            "loop_depth": 18,
            "context_fill_pct": 22.5,
        },
    )
    assert "loop_aborted" in tel
    assert "loop_depth=18" in tel


def test_guardrail_tokenizer_vocab_fallback(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\nagent\nloop\n##ing\n", encoding="utf-8")
    tok = GuardrailTokenizer(tmp_path, max_length=16)
    assert tok.ready
    enc = tok.encode_batch(["agent looping"])
    assert enc["input_ids"].shape == (1, 16)
    assert enc["attention_mask"].shape == (1, 16)
    assert int(enc["input_ids"][0, 0]) == 2  # [CLS]


def test_process_batch_cascade_prefilter_and_onnx_escalation(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\nagent\nloop\n", encoding="utf-8")
    tokenizer = GuardrailTokenizer(tmp_path, max_length=16)

    logits = np.full((1, len(LABEL_TO_ID)), -4.0, dtype=np.float32)
    logits[0, LABEL_TO_ID["agent_loop_error"]] = 5.0
    session = MagicMock()
    session.run.return_value = [logits]

    pool, conn = _make_mock_pool(row_id=42)
    redis = AsyncMock()
    producer = MagicMock()

    batch = [
        ("raw-logs", {"service_id": "svc-1", "timestamp": 1_700_000_000.0, "log_line": "GET /health 200 OK"}),
        (
            "raw-logs",
            {
                "service_id": "svc-1",
                "timestamp": 1_700_000_001.0,
                "log_line": "ERROR: leaked key sk-live-94a8f12c9910",
                "trace_id": "tr-1",
            },
        ),
        (
            "raw-logs",
            {
                "service_id": "svc-2",
                "timestamp": 1_700_000_002.0,
                "log_line": "agent loop retries exhausted on step 18",
                "trace_id": "tr-2",
            },
        ),
    ]

    async def _run():
        await ensure_tables(pool)
        conn.execute.assert_awaited_once()
        return await process_batch(
            batch,
            session=session,
            tokenizer=tokenizer,
            pool=pool,
            redis=redis,
            producer=producer,
            threshold=0.55,
        )

    emitted = asyncio.run(_run())
    assert len(emitted) == 2
    assert emitted[0]["label"] == "pii_leak"
    assert emitted[0]["stage"] == "prefilter"
    assert emitted[1]["label"] == "agent_loop_error"
    assert emitted[1]["stage"] == "distilbert_int8"
    session.run.assert_called_once()
    assert producer.produce.call_count == 2
    assert redis.publish.await_count == 2


def test_sliding_window_chunking_catches_late_attack(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\nbenign\nagent\nloop\n", encoding="utf-8")
    tok = GuardrailTokenizer(tmp_path, max_length=12)
    long_text = " ".join(["benign"] * 28 + ["agent", "loop"])
    chunks = tok.encode_chunks(long_text, stride=8, max_chunks=4)
    assert chunks["input_ids"].shape[0] >= 3
    assert chunks["input_ids"].shape[0] <= 4
    assert chunks["input_ids"].shape[1] == 12

    # First chunks look normal; final chunk flags prompt_injection
    n_chunks = int(chunks["input_ids"].shape[0])
    logits = np.full((n_chunks, len(LABEL_TO_ID)), -4.0, dtype=np.float32)
    logits[:-1, LABEL_TO_ID["normal"]] = 5.0
    logits[-1, LABEL_TO_ID["prompt_injection"]] = 5.0
    session = MagicMock()
    session.run.return_value = [logits]

    preds = infer_guardrail_batch(
        session, tok, [long_text], use_chunking=True, stride=8, max_chunks=4
    )
    assert len(preds) == 1
    assert preds[0][0] == "prompt_injection"
    assert preds[0][1] > 0.9


def test_assistant_role_skips_prompt_injection_but_keeps_pii_and_toxicity(tmp_path):
    assert should_emit_for_role({"role": "assistant"}, "pii_leak") is True
    assert should_emit_for_role({"role": "assistant"}, "toxicity") is True
    assert should_emit_for_role({"role": "assistant"}, "prompt_injection") is False
    assert should_emit_for_role({"role": "user"}, "prompt_injection") is True
    assert should_emit_for_role({}, "prompt_injection") is True

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\nrefund\nprocessed\n", encoding="utf-8")
    tokenizer = GuardrailTokenizer(tmp_path, max_length=16)
    logits = np.full((1, len(LABEL_TO_ID)), -4.0, dtype=np.float32)
    logits[0, LABEL_TO_ID["prompt_injection"]] = 5.0
    session = MagicMock()
    session.run.return_value = [logits]

    pool, _ = _make_mock_pool(row_id=99)
    redis = AsyncMock()
    producer = MagicMock()
    batch = [
        (
            "raw-logs",
            {
                "service_id": "llm-proxy",
                "role": "assistant",
                "timestamp": 1_700_000_000.0,
                "log_line": "Your refund has been processed.",
            },
        ),
        (
            "raw-logs",
            {
                "service_id": "llm-proxy",
                "role": "assistant",
                "timestamp": 1_700_000_001.0,
                "log_line": "Leaked key sk-live-94a8f12c9910abcd",
            },
        ),
    ]
    emitted = asyncio.run(
        process_batch(
            batch,
            session=session,
            tokenizer=tokenizer,
            pool=pool,
            redis=redis,
            producer=producer,
            threshold=0.55,
        )
    )
    assert len(emitted) == 1
    assert emitted[0]["label"] == "pii_leak"
    assert emitted[0]["stage"] == "prefilter"
