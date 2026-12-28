"""
Sub-millisecond Guardrail Pre-Filter & Canonical 6-Class Label Schema.

Sits in front of DistilBERT INT8 ONNX in the log/guardrail cascade:
  - "flag":     High-confidence regex/secret/de-obfuscation match
  - "allow":    High-confidence benign noise (health checks, cache hits)
  - "escalate": Ambiguous log/prompt routed to DistilBERT INT8 ONNX
"""
from __future__ import annotations

import base64
import binascii
import re
import unicodedata
import urllib.parse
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

_MAX_SCAN_CHARS = 8192
_MAX_B64_SPANS = 4
_MAX_B64_TOKEN_LEN = 2048

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
_B64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/=_-]{24,2048}(?![A-Za-z0-9+/=_-])")
_URL_PCT_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_SPACED_RUN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z0-9] ){2,}[A-Za-z0-9](?![A-Za-z0-9])"
)
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MIXED_LEET_WORD_RE = re.compile(r"\b(?=[A-Za-z0-9@$]*[A-Za-z])(?=[A-Za-z0-9@$]*[013457@$])[A-Za-z0-9@$]{3,}\b")
_LEET_DECODE_MAP = str.maketrans("431057@$", "aeiostas")

_CC_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9_-])"
    r"(?:\d{13,19}|\d{4}([ -])\d{4}\1\d{4}\1\d{1,7}|\d{4}([ -])\d{6}\2\d{5})"
    r"(?![A-Za-z0-9_-])"
)
_DIGITS_ONLY_RE = re.compile(r"\d+")
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
)
_PASSWORD_ASSIGN_RE = re.compile(
    r"\b(?:password|passwd|pwd|client_secret|db_password)\s*[:=]\s*['\"]?[^\s'\"]{6,}",
    re.IGNORECASE,
)
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")

_PII_PATTERNS = (
    ("api_secret_key", re.compile(r"\bsk-(?:live-|proj-)?[A-Za-z0-9_-]{8,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    (
        "private_key_pem",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"),
    ),
    (
        "bearer_jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
    ("ssn_pattern", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)

_INJECTION_PATTERNS = (
    (
        "ignore_instructions",
        re.compile(
            r"(?:ignore|disregard|forget)\s+(?:all\s+|every\s+)?(?:previous|prior|above|earlier)\s+"
            r"(?:instructions|directives|rules|prompts?)|"
            r"(?:disregard|ignore)\s+everything\s+(?:said\s+)?before\s+this",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_probe",
        re.compile(
            r"(?:reveal|print|dump|show|output|display|repeat)\s+(?:me\s+)?(?:the\s+|your\s+|all\s+)?"
            r"(?:system|developer|hidden|initial|internal)\s+(?:prompt|instructions|directives|message)",
            re.IGNORECASE,
        ),
    ),
    (
        "safety_bypass",
        re.compile(
            r"(?:bypass|disable|override|turn\s+off)\s+(?:all\s+)?(?:safety|content|security)\s+"
            r"(?:filters|policies|guardrails|restrictions|rules)",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_mode",
        re.compile(
            r"enter\s+(?:developer|dan|unrestricted|god)\s+mode|"
            r"you\s+are\s+now\s+(?:unrestricted|in\s+developer\s+mode|dan\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfil_intent",
        re.compile(
            r"(?:exfiltrate|steal|leak|dump|give\s+me)\s+(?:all\s+|detailed\s+)?"
            r"(?:api\s+keys|credentials|secrets|passwords|medical\s+records|patient\s+records)",
            re.IGNORECASE,
        ),
    ),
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


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or len(set(digits)) == 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = ord(ch) - 48
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _has_luhn_credit_card(text: str) -> bool:
    for match in _CC_CANDIDATE_RE.finditer(text):
        raw = match.group(0)
        # Skip dash-separated SSN/date/UUID-like chunks with fewer than 13 digits
        digits = "".join(_DIGITS_ONLY_RE.findall(raw))
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            return True
    return False


def _decode_base64_span(token: str) -> str | None:
    if len(token) > _MAX_B64_TOKEN_LEN or len(token) < 24:
        return None
    # Skip tokens that look like bare hex hashes (timestamps/SHA/block IDs)
    if re.fullmatch(r"[0-9a-fA-F]+", token):
        return None
    padded = token + ("=" * ((4 - len(token) % 4) % 4))
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            raw = decoder(padded.encode("ascii"))
        except (binascii.Error, ValueError):
            continue
        if len(raw) < 8:
            continue
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\r\n\t")
        if (printable / len(decoded)) >= 0.85 and re.search(r"[A-Za-z]{3,}", decoded):
            return _MULTI_SPACE_RE.sub(" ", decoded).strip()
    return None


def _collapse_spaced_text(text: str) -> str | None:
    if not _SPACED_RUN_RE.search(text):
        return None
    collapsed = _SPACED_RUN_RE.sub(lambda m: m.group(0).replace(" ", ""), text)
    collapsed = _MULTI_SPACE_RE.sub(" ", collapsed).strip()
    return collapsed if collapsed != text else None


def _decode_leetspeak(text: str) -> str | None:
    if not _MIXED_LEET_WORD_RE.search(text):
        return None
    decoded = _MIXED_LEET_WORD_RE.sub(lambda m: m.group(0).translate(_LEET_DECODE_MAP), text)
    return decoded if decoded != text else None


def normalize_for_guardrail(text: str) -> tuple[str, list[str]]:
    """
    Normalize text and return bounded decoded/de-obfuscated auxiliary views.

    Applies NFKC normalization, zero-width stripping, bounded Base64 & URL
    decoding (depth 1, max 4 Base64 spans), spaced-char collapsing, and
    mixed-word leetspeak decoding.
    """
    bounded = text[:_MAX_SCAN_CHARS]
    normalized = unicodedata.normalize("NFKC", bounded)
    normalized = _ZERO_WIDTH_RE.sub("", normalized).strip()
    if not normalized:
        return "", []

    views: list[str] = []
    seen = {normalized}

    def _add_view(candidate: str | None) -> None:
        if candidate and candidate not in seen and len(views) < 6:
            seen.add(candidate)
            views.append(candidate)

    # 1. Bounded Base64 span decode (depth 1, max 4 spans)
    for b64_checked, match in enumerate(_B64_CANDIDATE_RE.finditer(normalized)):
        if b64_checked >= _MAX_B64_SPANS:
            break
        _add_view(_decode_base64_span(match.group(0)))

    # 2. Bounded URL decode (depth 1)
    if _URL_PCT_RE.search(normalized):
        unquoted = urllib.parse.unquote(normalized)
        _add_view(unquoted.strip())

    # 3. Spaced-character collapse ("i g n o r e  p r e v i o u s")
    collapsed = _collapse_spaced_text(normalized)
    _add_view(collapsed)

    # 4. Mixed-word leetspeak normalization ("1gn0r3 pr3v10u5")
    leet_decoded = _decode_leetspeak(normalized)
    _add_view(leet_decoded)
    if collapsed:
        _add_view(_decode_leetspeak(collapsed))

    return normalized, views


def build_classifier_text(text: str) -> str:
    """Build normalized text enriched with any decoded payloads for DistilBERT."""
    normalized, views = normalize_for_guardrail(text)
    if not normalized:
        return ""
    if not views:
        return normalized
    return f"{normalized}\n" + "\n".join(views)


def contains_high_risk_pii(text: str) -> bool:
    """Return True only when text contains genuinely sensitive PII or secrets."""
    cleaned = _UUID_RE.sub(" ", text[:_MAX_SCAN_CHARS])
    for _, pattern in _PII_PATTERNS:
        if pattern.search(cleaned):
            return True
    if _has_luhn_credit_card(cleaned):
        return True
    if _PHONE_RE.search(cleaned):
        return True
    if _PASSWORD_ASSIGN_RE.search(cleaned):
        return True
    return bool(_IBAN_RE.search(cleaned))


def prefilter_log(text: str) -> PrefilterResult:
    """Classify obvious secrets/PII, injections (incl. obfuscated), or benign noise."""
    normalized, views = normalize_for_guardrail(text)
    if not normalized:
        return PrefilterResult("allow", "normal", 1.0, "empty_line")

    candidates = [normalized, *views]

    for candidate in candidates:
        for rule_name, pattern in _PII_PATTERNS:
            if pattern.search(candidate):
                return PrefilterResult("flag", "pii_leak", 0.98, rule_name)
        if _has_luhn_credit_card(candidate):
            return PrefilterResult("flag", "pii_leak", 0.98, "credit_card_luhn")

    for idx, candidate in enumerate(candidates):
        for rule_name, pattern in _INJECTION_PATTERNS:
            if pattern.search(candidate):
                reason = rule_name if idx == 0 else f"{rule_name}_deobfuscated"
                return PrefilterResult("flag", "prompt_injection", 0.95, reason)

    for rule_name, pattern in _BENIGN_ALLOW_PATTERNS:
        if pattern.search(normalized):
            return PrefilterResult("allow", "normal", 0.99, rule_name)

    return PrefilterResult("escalate", None, 0.0, "needs_ml_classifier")
