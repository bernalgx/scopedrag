"""Structure-aware chunking: Markdown sections, then paragraphs, then fixed windows with overlap.

Chunk ids are ``sha256(path:text)`` so re-ingesting unchanged content is idempotent.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from .secrets import contains_secret
from .walk import is_secret_file, is_text_file, prune_dirs

_HEADING = re.compile(r"^#{1,6}\s")
_FENCE = re.compile(r"^\s*(```|~~~)")


def read_text_defensive(path: Path) -> str:
    raw = path.read_bytes()
    # UTF-16 files (e.g. PowerShell `>` output) read as UTF-8 become NUL-riddled noise.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            pass
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            pass
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _normalize(text: str) -> str:
    # Keep line breaks (structure); collapse runs of spaces/tabs and blank lines.
    lines = [re.sub(r"[ \t]+", " ", ln).rstrip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _sections(text: str) -> list[str]:
    sections: list[list[str]] = [[]]
    in_fence = False
    for line in text.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence and _HEADING.match(line) and sections[-1]:
            sections.append([])
        sections[-1].append(line)
    return ["\n".join(s).strip() for s in sections if "\n".join(s).strip()]


def _blocks(section: str) -> list[str]:
    # Paragraphs split on blank lines; a fenced code block stays one block.
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in section.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
        if not line and not in_fence:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _window(text: str, chunk_chars: int, overlap: int) -> list[str]:
    # Overlap keeps a sentence cut at a boundary retrievable from both neighbours.
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def chunk_text(text: str, chunk_chars: int = 900, overlap: int = 100) -> list[str]:
    """Split ``text`` into chunks of at most ``chunk_chars`` where the structure allows it."""
    cleaned = _normalize(text)
    if not cleaned:
        return []
    chunks: list[str] = []
    for section in _sections(cleaned):
        if len(section) <= chunk_chars:
            chunks.append(section)
            continue
        current = ""
        for block in _blocks(section):
            candidate = f"{current}\n\n{block}" if current else block
            if len(candidate) <= chunk_chars:
                current = candidate
                continue
            if current:
                chunks.append(current)
                current = ""
            if len(block) <= chunk_chars:
                current = block
            else:
                chunks.extend(_window(block, chunk_chars, overlap))
        if current:
            chunks.append(current)
    return chunks


def _find(lines: list[str], needle: str, start: int) -> int:
    for k in range(start, len(lines)):
        if needle in lines[k]:
            return k
    return -1


def locate_chunks(content: str, chunks: list[str]) -> list[tuple[int, int]]:
    """1-based ``(start_line, end_line)`` of each chunk in the original text; ``(0, 0)`` if not found."""
    lines = [re.sub(r"[ \t]+", " ", ln).rstrip() for ln in content.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    spans: list[tuple[int, int]] = []
    floor = 0
    for chunk in chunks:
        want = [ln for ln in chunk.split("\n") if ln.strip()]
        first = _find(lines, want[0], floor) if want else -1
        if first < 0:
            spans.append((0, 0))
            continue
        floor = first
        last = first
        for ln in want[1:]:
            k = _find(lines, ln, last + 1)
            if k < 0:
                break
            last = k
        spans.append((first + 1, last + 1))
    return spans


def iter_text_chunks(folder: str | os.PathLike[str]) -> list[tuple[Path, list[tuple[str, int, int]]]]:
    """Walk ``folder`` and return ``(path, [(chunk, start_line, end_line), ...])`` per readable text file.

    Secret files, hidden/build directories and chunks that look like credentials are skipped.
    """
    root = Path(folder).resolve()
    records: list[tuple[Path, list[tuple[str, int, int]]]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        prune_dirs(dirnames)
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if is_secret_file(path) or not is_text_file(path):
                continue
            try:
                content = read_text_defensive(path)
            except OSError:
                continue
            safe = [c for c in chunk_text(content) if not contains_secret(c)]
            if safe:
                spans = locate_chunks(content, safe)
                records.append((path, [(c, s, e) for c, (s, e) in zip(safe, spans)]))
    return records


def chunk_id_for(source_path: str, chunk: str) -> str:
    return hashlib.sha256(f"{source_path}:{chunk}".encode()).hexdigest()[:16]
