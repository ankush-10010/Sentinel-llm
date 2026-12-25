"""Unit tests for the labeled LLM & agent trace generator."""
from ml.generators.agent_trace_gen import (
    DEFAULT_TOKEN_STATS,
    generate_agent_traces,
    load_azure_llm_distributions,
)


def test_load_azure_llm_distributions_offline_fallback():
    stats = load_azure_llm_distributions(use_remote=False)
    assert stats == DEFAULT_TOKEN_STATS


def test_generate_agent_traces_links_telemetry_and_logs_by_trace_id():
    traces = generate_agent_traces(n_traces=300, anomaly_ratio=0.25, seed=42, use_remote=False)
    assert len(traces) == 300

    labels = {item["true_label"] for item in traces}
    assert "normal" in labels
    assert "agent_loop" in labels
    assert "prompt_injection" in labels

    for item in traces:
        assert item["telemetry"]["trace_id"] == item["trace_id"]
        assert item["log"]["trace_id"] == item["trace_id"]
        assert item["telemetry"]["ttft_ms"] > 0
        assert item["log"]["log_line"]
