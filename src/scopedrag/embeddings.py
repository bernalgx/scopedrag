"""Embeddings and chat over a local Ollama server using plain HTTP (no SDK).

``offline=True`` gives a deterministic 8-dimensional hash vector for tests. It is NOT semantic.
"""

from __future__ import annotations

import hashlib
import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_TIMEOUT = float(os.environ.get("SCOPEDRAG_OLLAMA_TIMEOUT", "600"))
EMBED_MODEL = os.environ.get("SCOPEDRAG_EMBED_MODEL", "qwen3-embedding:0.6b")
CHAT_MODEL = os.environ.get("SCOPEDRAG_CHAT_MODEL", "qwen3:8b")


def _post(endpoint: str, payload: dict[str, object]) -> dict[str, object]:
    request = Request(
        f"{OLLAMA_URL}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=OLLAMA_TIMEOUT) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (OSError, URLError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Ollama request failed at {endpoint}: {exc}") from exc
    if not isinstance(result, dict):
        raise TypeError(f"Ollama returned an invalid response from {endpoint}")
    return result


def embed_text(text: str, offline: bool = True) -> list[float]:
    if not offline:
        result = _post("/api/embeddings", {"model": EMBED_MODEL, "prompt": text})
        embedding = result.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise RuntimeError("Ollama returned no embedding")
        return [float(v) for v in embedding]
    digest = hashlib.sha256(text.lower().encode("utf-8")).digest()
    vector: list[float] = []
    for index in range(8):
        value = (digest[index] / 255.0) * 2.0 - 1.0
        vector.append(-value if index % 2 == 0 else value)
    return vector


def chat(prompt: str, model: str | None = None) -> str:
    result = _post(
        "/api/chat",
        {
            "model": model or CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"num_predict": 512},
        },
    )
    message = result.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise TypeError("Ollama returned no chat content")
    return message["content"].strip()
