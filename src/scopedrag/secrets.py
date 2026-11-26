"""Secret detection for chunk content. Chunks that match are never embedded or stored."""

from __future__ import annotations

import re

_SECRET_PATTERNS = [
    r"-----BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    r"\bAKIA[0-9A-Z]{16}\b",  # AWS access key id
    r"\b(?:sk|pk|rk)-[A-Za-z0-9]{20,}\b",  # OpenAI/Stripe-style secret keys
    r"\bghp_[A-Za-z0-9]{36}\b",  # GitHub personal access token
    r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b",  # Slack tokens
    r"(?i)\b(api[_-]?key|secret[_-]?key|access[_-]?token|client[_-]?secret)\s*[:=]\s*['\"]?[A-Za-z0-9_\-/+]{16,}",
    r"(?i)\bpassword\s*[:=]\s*['\"]?\S{6,}",
    r"(?i)\b(service_role_key|service_secret|db_password|database_url)\s*[:=]",
    r"(?i)postgres(?:ql)?://[^:\s]+:[^@\s]+@",  # DB connection string with embedded credentials
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",  # JWT-looking string
]

_SECRET_REGEX = [re.compile(p) for p in _SECRET_PATTERNS]


def contains_secret(text: str) -> bool:
    return any(rx.search(text) for rx in _SECRET_REGEX)
