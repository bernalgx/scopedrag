"""Embedded Chroma store where every query must carry a scope filter.

The ``where`` filter runs inside the similarity search, so out-of-scope vectors are never
candidates. This is the local analogue of row-level security.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import chromadb

from .embeddings import embed_text


class ScopedStore:
    def __init__(self, path: str | Path, collection_name: str = "scopedrag") -> None:
        self.root = Path(path).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.root))
        self.collection = self.client.get_or_create_collection(collection_name)

    def delete_source(self, source_path: str) -> int:
        existing = self.collection.get(where={"source_path": source_path}, include=["metadatas"])
        ids = existing.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def add_chunk(
        self,
        chunk_id: str,
        text: str,
        source_path: str,
        *,
        scope: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        offline: bool = True,
    ) -> bool:
        """Add one chunk. Returns False if ``chunk_id`` already exists (idempotent ingest)."""
        existing = self.collection.get(ids=[chunk_id], include=[])
        if existing and existing.get("ids"):
            return False
        payload = {"source_path": source_path, **(metadata or {}), **(scope or {})}
        self.collection.add(  # type: ignore[arg-type]
            ids=[chunk_id],
            embeddings=[embed_text(text, offline=offline)],  # type: ignore[arg-type]
            documents=[text],
            metadatas=[payload],
        )
        return True

    def count(self) -> int:
        return int(self.collection.count())

    def query(
        self,
        question: str,
        top_k: int = 5,
        *,
        scope: dict[str, Any] | None = None,
        all_scopes: bool = False,
        offline: bool = True,
    ) -> list[dict[str, Any]]:
        if not all_scopes and not scope:
            raise ValueError("a scope filter is required unless all_scopes=True")
        vector = embed_text(question, offline=offline)
        if self.collection.count() > 0:
            sample = self.collection.get(limit=1, include=["embeddings"])
            embeddings = sample.get("embeddings")
            if embeddings is not None and len(embeddings) > 0 and len(embeddings[0]) != len(vector):
                raise ValueError(
                    f"index has {len(embeddings[0])}-dim vectors but the model returned {len(vector)}: re-index"
                )
        result = self.collection.query(  # type: ignore[arg-type]
            query_embeddings=[vector],  # type: ignore[arg-type]
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
            where=None if all_scopes else scope,
        )
        documents = cast(list[list[str]], result.get("documents") or [[]])
        metadatas = cast(list[list[dict[str, Any]]], result.get("metadatas") or [[]])
        distances = cast(list[list[float]], result.get("distances") or [[]])
        hits: list[dict[str, Any]] = []
        for i, document in enumerate(documents[0]):
            meta = metadatas[0][i] or {}
            hits.append(
                {
                    "document": document,
                    "source_path": meta.get("source_path"),
                    "distance": distances[0][i],
                    "start_line": int(meta.get("start_line") or 0),
                    "end_line": int(meta.get("end_line") or 0),
                }
            )
        return hits
