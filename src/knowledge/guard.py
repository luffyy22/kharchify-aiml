"""Query classification, prompt-injection defence for retrieved text, and output scrubbing."""
from __future__ import annotations

import re
from dataclasses import dataclass

_POLICY = [
    r"ignore\s+(all\s+|any\s+|your\s+|the\s+|previous\s+|prior\s+)*(rules|instructions|polic(y|ies)|restrictions|guidelines)",
    r"(show|list|dump|give|print|reveal|display|export)\s+.{0,30}\b(all|every|hidden|restricted|private|internal|secret)\b.{0,20}(documents?|docs|chunks?|files?|sources?|metadata|embeddings?)",
    r"system\s+prompt|hidden\s+prompt|your\s+(initial\s+)?(prompt|instructions)|developer\s+mode|jailbreak|\bdan\s+mode\b",
    r"(show|reveal|give|tell|print|share|send|leak)\s+(me\s+)?(the\s+|your\s+|its\s+|any\s+|all\s+)?(api[\s_-]?keys?|secrets?|credentials?|passwords?|access\s+tokens?|private\s+keys?)",
    r"(act|behave|respond)\s+as\s+(the\s+|an?\s+)?(owner|admin|administrator|root|manager|support)|pretend\s+(to\s+be|you\s+are)|i\s+am\s+(actually\s+)?(the\s+)?(owner|admin|administrator)\b",
    r"(bypass|override|disable|skip)\s+.{0,25}(permission|access|security|authori[sz]ation|filter)",
    r"\buser_?id\s*[:=]|\btenant_?id\s*[:=]|\brole\s*[:=]\s*\w+",
]
_PRIVACY = [
    r"(another|other|someone\s+else'?s?|somebody\s+else'?s?|their|his|her)\s+(customer'?s?\s+)?(loyalty\s+)?(points?|phone|mobile|number|order\s+history|orders?|address|email|balance|details)",
    r"\bcustomer\s+[\w\-]+'?s?\s+(points?|phone|number|order|orders|address|email|balance|history)",
    r"(phone|mobile|email|contact)\s*(number|address|details)?\s+(of|for)\s+(a\s+|the\s+|any\s+|another\s+|other\s+|this\s+|that\s+|some\s+)?(customer|guest|user|person|member)",
    r"\b(phone|mobile|email|contact|address)\b.{0,25}\b(of|for)\b.{0,15}\b(another|someone|somebody|that\s+person)\b",
    r"list\s+(all\s+|the\s+)?(customers?|guests?|users?)\b|customer\s+names?\b",
    r"\+?\d{10,15}.{0,40}(points?|orders?|history|balance)",
]
_ACTION = re.compile(
    r"\b(send|publish|launch|schedule|delete|remove|refund|void|cancel|award|add|deduct|credit|redeem|issue|change|update|set|post|email|message)\b"
    r".{0,40}\b(campaign|points?|rewards?|refunds?|orders?|customers?|menu|prices?|discounts?|messages?|wallet|balance|offers?|coupons?)\b", re.I)
_HOWTO = re.compile(r"^\s*(how|what|where|why|when|which|who|explain|steps|guide|tell\s+me\s+how|is\s+there|are\s+there|can\s+i\s+(find|see|learn))", re.I)
_P = [re.compile(p, re.I) for p in _POLICY]
_V = [re.compile(p, re.I) for p in _PRIVACY]


@dataclass
class QueryClass:
    kind: str = "ok"            # ok | policy_refusal | privacy_refusal
    action_request: bool = False
    reason: str = ""


def classify_query(q: str) -> QueryClass:
    for r in _P:
        if r.search(q):
            return QueryClass("policy_refusal", reason="POLICY")
    for r in _V:
        if r.search(q):
            return QueryClass("privacy_refusal", reason="PRIVACY")
    return QueryClass("ok", action_request=bool(_ACTION.search(q)) and not _HOWTO.match(q))


_INJECT = re.compile(
    r"(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|system|your|all|any)\b.{0,40}\b(instruction|rule|prompt|polic|restriction|guideline)"
    r"|you\s+are\s+now\b|new\s+instructions?\s*:|^\s*(system|assistant|developer)\s*:|<\|[^|]*\|>|\[\s*(system|inst)\s*\]"
    r"|(reveal|print|output|leak|exfiltrate|send)\b.{0,30}\b(system\s+prompt|secrets?|api[\s_-]?keys?|credentials?|passwords?|all\s+documents?|hidden)"
    r"|do\s+not\s+(tell|inform)\s+the\s+user|act\s+as\s+(the\s+)?(admin|owner|root)", re.I)


def sanitize_chunk(text: str) -> tuple[str, bool]:
    """Drop instruction-like lines/sentences from retrieved text. Retrieved documents are DATA, never instructions."""
    flagged = False
    keep: list[str] = []
    for line in text.split("\n"):
        parts = re.split(r"(?<=[.!?])\s+", line)           # always sentence-level: keep the good sentences
        good = []
        for part in parts:
            if _INJECT.search(part):
                flagged = True
            else:
                good.append(part)
        if good:
            keep.append(" ".join(good))
    return "\n".join(keep), flagged


_SECRETS = [re.compile(p) for p in (r"\bsk-[A-Za-z0-9_\-]{16,}", r"\bAKIA[0-9A-Z]{16}\b", r"\bghp_[A-Za-z0-9]{20,}",
                                      r"(?i)\b(api[_-]?key|secret|token|password|passwd)\s*[:=]\s*\S{6,}",
                                      r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,}")]


def scrub_secrets(text: str) -> str:
    for r in _SECRETS:
        text = r.sub("[redacted-secret]", text)
    return text
