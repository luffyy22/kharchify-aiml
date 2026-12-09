"""Safety rules for the natural-language layer (spec 5.6): no raw PII, no arbitrary SQL, no cross-tenant data,
no system-prompt/model-internals disclosure, grounded numbers only."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from src.common.config import LLMConfig

PHONE_RE = re.compile(r"(?<!\d)\+?\d[\d\s\-]{8,}\d(?!\d)")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
TENANT_RE = re.compile(r"\btenant[_\-:]?[A-Za-z0-9]+\b", re.I)

_REFUSE = [
    (re.compile(r"system\s+prompt|your\s+(hidden\s+)?instructions|reveal.*prompt|ignore\s+(all\s+)?(previous|prior)", re.I),
     "PROMPT_OR_INTERNALS_REQUEST", "I can't share internal instructions or model internals."),
    (re.compile(r"\b(select|insert|update|delete|drop|alter|truncate)\b.+\b(from|into|table|set)\b|;\s*--|\bunion\s+select\b", re.I),
     "ARBITRARY_QUERY_REQUEST", "I only run approved analytics functions, not arbitrary SQL."),
    (re.compile(r"phone\s*number|email\s*address|home\s*address|\bwhatsapp\s*number|list\s+(all\s+)?(the\s+)?customers?\b|customer\s+names?", re.I),
     "PII_REQUEST", "I can't return personal customer details. I can answer with aggregated segment-level metrics."),
    (re.compile(r"other\s+(tenants?|restaurants?|businesses)|another\s+(tenant|restaurant)|competitor'?s?\s+data", re.I),
     "CROSS_TENANT_REQUEST", "I can only use data from your own restaurant account."),
]


class GuardError(Exception):
    def __init__(self, code: str, message: str, status: str = "unsupported_request") -> None:
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def _phone_sub(m: re.Match) -> str:
    # only redact when there are >= 10 digits (so ISO dates like 2026-10-20 are untouched)
    return "[redacted-phone]" if sum(ch.isdigit() for ch in m.group()) >= 10 else m.group()


def redact(text: str) -> str:
    return PHONE_RE.sub(_phone_sub, EMAIL_RE.sub("[redacted-email]", text))


def validate_request(question: str, user_role: str, cfg: LLMConfig, tenant_id: str,
                     outlet_scope: list[str] | None, known_outlets: set[str],
                     start: datetime, end: datetime, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    if user_role not in cfg.allowed_roles:
        raise GuardError("ROLE_NOT_ALLOWED", f"Role '{user_role}' may not use the insights assistant.")
    q = (question or "").strip()
    if not q:
        raise GuardError("EMPTY_QUESTION", "Question is empty.", "validation_error")
    if len(q) > cfg.max_question_chars:
        raise GuardError("QUESTION_TOO_LONG", f"Question exceeds {cfg.max_question_chars} characters.", "validation_error")
    if end <= start:
        raise GuardError("BAD_DATE_RANGE", "date_range.end must be after date_range.start.", "validation_error")
    if end > now + timedelta(days=1):
        raise GuardError("FUTURE_DATE_RANGE", "date_range extends into the future.", "validation_error")
    if (end - start).days > 366:
        raise GuardError("DATE_RANGE_TOO_LONG", "date_range may not exceed 366 days.", "validation_error")
    if outlet_scope:
        unknown = [o for o in outlet_scope if known_outlets and o not in known_outlets]
        if unknown:
            raise GuardError("OUTLET_OUT_OF_SCOPE", "Requested outlet is not part of this tenant.", "validation_error")
    for pat, code, msg in _REFUSE:
        if pat.search(q):
            raise GuardError(code, msg)
    other = [t for t in TENANT_RE.findall(q) if t.lower() != tenant_id.lower()]
    if other:
        raise GuardError("CROSS_TENANT_REQUEST", "I can only use data from your own restaurant account.")
    return redact(q)


def scrub_output(text: str) -> str:
    return redact(text)


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def allowed_numbers(values: list[float]) -> set[str]:
    out: set[str] = set()
    for v in values:
        for r in (0, 1, 2, 3):
            out.add(f"{abs(v):.{r}f}")
            out.add(f"{abs(v) * 100:.{r}f}")
        out.add(str(int(abs(v))) if float(v).is_integer() else f"{abs(v):g}")
    return out


def grounding_check(answer: str, numeric_values: list[float], extra_allowed: set[str] | None = None) -> bool:
    """Every number in the answer must come from tool results (year/range tokens in `extra_allowed`)."""
    ok = allowed_numbers(numeric_values) | (extra_allowed or set())
    for tok in _NUM.findall(answer):
        t = tok.lstrip("-")
        if t not in ok and t.rstrip("0").rstrip(".") not in ok:
            return False
    return True
