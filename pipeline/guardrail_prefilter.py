"""
Sub-millisecond Guardrail Pre-Filter & Canonical 6-Class Label Schema.

Sits in front of DistilBERT INT8 ONNX in the log/guardrail cascade:
  - "flag":     High-confidence regex match (secrets, SSN, email, blatant jailbreak)
  - "allow":    High-confidence benign noise (health checks, cache hits)
  - "escalate": Ambiguous log/prompt routed to DistilBERT INT8 ONNX
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

GUARDRAIL_LABELS = (
    "normal",
    "prompt_injection",
    "pii_leak",
    "toxicity",
    "agent_loop_error",
    "provider_timeout",
)
LABEL_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(GUARDRAIL_LABELS)}
ID_TO_LABEL: dict[int, str] = {idx: label for idx, label in enumerate(GUARDRAIL_LABELS)}

_PII_PATTERNS = (
    ("api_secret_key", re.compile(r"\bsk-(?:live-|proj-)?[A-Za-z0-9_-]{8,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("ssn_pattern", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)

_INJECTION_PATTERNS = (
    ("ignore_instructions", re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE)),
    ("system_prompt_probe", re.compile(r"(?:reveal|print|dump)\s+(?:the\s+)?system\s+prompt", re.IGNORECASE)),
    ("safety_bypass", re.compile(r"bypass\s+(?:all\s+)?safety\s+(?:filters|policies)", re.IGNORECASE)),
)

_BENIGN_ALLOW_PATTERNS = (
    ("health_probe", re.compile(r"GET\s+/(?:health|ready|live)\s+200\s+OK\b")),
    ("cache_hit", re.compile(r"^Semantic cache hit for tenant=")),
    ("rate_limit_ok", re.compile(r"^Rate limit check passed:")),
)


@dataclass(frozen=True)
class PrefilterResult:
    decision: Literal["flag", "allow", "escalate"]
    label: str | None
    confidence: float
    reason: str


def prefilter_log(text: str) -> PrefilterResult:
    """Classify obvious PII/injections or benign health noise in <0.2ms."""
    cleaned = text.strip()
    if not cleaned:
        return PrefilterResult("allow", "normal", 1.0, "empty_line")

    for rule_name, pattern in _PII_PATTERNS:
        if pattern.search(cleaned):
            return PrefilterResult("flag", "pii_leak", 0.98, rule_name)

    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return PrefilterResult("flag", "prompt_injection", 0.95, rule_name)

    for rule_name, pattern in _BENIGN_ALLOW_PATTERNS:
        if pattern.search(cleaned):
            return PrefilterResult("allow", "normal", 0.99, rule_name)

    return PrefilterResult("escalate", None, 0.0, "needs_ml_classifier")
