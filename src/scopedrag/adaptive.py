"""Adaptive retrieval depth and a token budget for the context sent to the model."""

from __future__ import annotations

import os
from typing import Any

DEFAULT_CONTEXT_BUDGET_TOKENS = 1500
CHARS_PER_TOKEN = 3.5
TRUNCATION_MARK = "[context truncated to fit budget]"


def context_budget_tokens() -> int:
    """Budget from SCOPEDRAG_CONTEXT_BUDGET_TOKENS; invalid or <= 0 falls back to the default."""
    try:
        value = int(os.environ.get("SCOPEDRAG_CONTEXT_BUDGET_TOKENS", ""))
    except ValueError:
        return DEFAULT_CONTEXT_BUDGET_TOKENS
    return value if value > 0 else DEFAULT_CONTEXT_BUDGET_TOKENS


def build_context(documents: list[str], budget_tokens: int | None = None) -> tuple[str, bool]:
    """Join whole documents in order while they fit; mark explicitly if anything is left out."""
    if not documents:
        return "", False
    cap = int((budget_tokens or context_budget_tokens()) * CHARS_PER_TOKEN)
    kept: list[str] = []
    used = 0
    for doc in documents:
        needed = len(doc) + (2 if kept else 0)
        if used + needed > cap:
            break
        kept.append(doc)
        used += needed
    truncated = len(kept) < len(documents)
    if truncated and not kept:
        kept.append(documents[0][:cap])  # first document alone exceeds the cap: cut it, don't drop it
    text = "\n\n".join(kept)
    return (f"{text}\n\n{TRUNCATION_MARK}", True) if truncated else (text, False)


def determine_k(
    query: str,
    hits: list[dict[str, Any]] | None = None,
    *,
    min_query_len: int = 4,
    distance_threshold: float = 0.45,
    tie_tolerance: float = 0.02,
) -> int:
    """Return 3, or escalate to 5 deterministically when retrieval looks uncertain.

    Escalate when: the query is very short, there are no hits, the top hit is far away
    (low confidence), or the top two hits are within ``tie_tolerance`` of each other.
    """
    cleaned = (query or "").strip()
    if len(cleaned) < min_query_len or not hits:
        return 5
    distances = [float(h["distance"]) for h in hits if isinstance(h, dict) and isinstance(h.get("distance"), (int, float))]
    if distances:
        if distances[0] > distance_threshold:
            return 5
        if len(distances) >= 2 and abs(distances[0] - distances[1]) <= tie_tolerance:
            return 5
    return 3
