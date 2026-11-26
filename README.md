# scopedrag

Small building blocks for **local-first RAG** where data from different projects must not leak into each other and secrets must never be embedded.

No framework, no SDK: plain Python, an embedded [Chroma](https://www.trychroma.com/) store, and raw HTTP to a local [Ollama](https://ollama.com/) server.

## What it does

| Piece | Purpose |
|---|---|
| `chunking` | Markdown-aware chunking (sections → paragraphs → overlapping windows), fenced code kept whole, stable `sha256` chunk ids, line spans per chunk |
| `secrets` / `walk` | Skips `.env`, key files, hidden/build dirs, and any chunk that looks like a credential, before embedding |
| `store.ScopedStore` | Chroma store where **every query needs a scope filter** (applied inside the similarity search, so out-of-scope vectors are never candidates) |
| `adaptive` | Deterministic top-k escalation (3 → 5 when the query is short, the best hit is far, or the top two tie) and a token budget for the context |
| `gate` | Per-project, per-role privacy gate: calls stay local unless the project is `cloud_allowed` **and** that role opted in; returns an auditable permit |
| `embeddings` | Ollama embeddings/chat over HTTP, plus an offline deterministic hash vector for tests (not semantic) |

## Quick start

```bash
pip install -e .
scopedrag --scope my-project index ./docs
scopedrag --scope my-project query "how does chunking work?"
# real embeddings + answer (needs a running Ollama):
scopedrag --online --scope my-project index ./docs
scopedrag --online --scope my-project query --answer "how does chunking work?"
```

```python
from scopedrag import ScopedStore, index_folder, retrieve

store = ScopedStore(".scopedrag")
index_folder("./docs", store, {"project_id": "my-project"}, offline=False)
print(retrieve(store, "how does chunking work?", {"project_id": "my-project"}, offline=False)["context"])
```

Environment variables: `OLLAMA_URL`, `SCOPEDRAG_EMBED_MODEL`, `SCOPEDRAG_CHAT_MODEL`, `SCOPEDRAG_OLLAMA_TIMEOUT`, `SCOPEDRAG_CONTEXT_BUDGET_TOKENS`.

## Status

Early (v0.1). It is extracted from a private personal-assistant project where the same ideas have been used and tested, and cleaned up into a standalone library. There are no published releases or external users yet; issues and pull requests are welcome.

## Development

```bash
uv sync
uv run pytest
```

## License

MIT
