"""High-level helpers: index a folder into a scope, then retrieve with adaptive k."""

from __future__ import annotations

import os
from typing import Any

from .adaptive import build_context, determine_k
from .chunking import chunk_id_for, iter_text_chunks
from .store import ScopedStore


def index_folder(
    folder: str | os.PathLike[str],
    store: ScopedStore,
    scope: dict[str, Any],
    *,
    offline: bool = True,
) -> dict[str, int]:
    """Chunk and store every readable text file under ``folder``. Re-running is idempotent."""
    if not scope:
        raise ValueError("scope is required so every chunk is tagged")
    added = skipped = 0
    for path, chunks in iter_text_chunks(folder):
        source = str(path)
        for text, start, end in chunks:
            ok = store.add_chunk(
                chunk_id_for(source, text),
                text,
                source,
                scope=scope,
                metadata={"start_line": start, "end_line": end},
                offline=offline,
            )
            added += ok
            skipped += not ok
    return {"added": added, "skipped": skipped}


def retrieve(
    store: ScopedStore,
    question: str,
    scope: dict[str, Any],
    *,
    offline: bool = True,
) -> dict[str, Any]:
    """Retrieve with k=3, re-query with k=5 if the first pass looks uncertain, and build a budgeted context."""
    hits = store.query(question, top_k=3, scope=scope, offline=offline)
    k = determine_k(question, hits)
    if k > len(hits):
        hits = store.query(question, top_k=k, scope=scope, offline=offline)
    context, truncated = build_context([h["document"] for h in hits])
    return {"hits": hits, "context": context, "truncated": truncated}
