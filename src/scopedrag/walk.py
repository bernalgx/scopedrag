"""Directory walk policy: which folders and files are never indexed."""

from __future__ import annotations

from pathlib import Path

SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    ".next",
    ".pytest_cache",
    ".mypy_cache",
    "tmp",
    ".idea",
    ".vscode",
}

SECRET_NAMES = {".env", ".env.local", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "known_hosts", "authorized_keys"}
TEXT_SUFFIXES = {".md", ".txt", ".py", ".json", ".yaml", ".yml", ".toml", ".csv", ".log"}


def prune_dirs(dirnames: list[str]) -> None:
    """Prune ``dirnames`` in place so ``os.walk`` skips build output, caches and hidden folders."""
    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]


def is_secret_file(path: Path) -> bool:
    name = path.name.lower()
    if name.startswith(".env") or name in SECRET_NAMES:
        return True
    return any(t in name for t in ("secret", "credential", "token", "key")) and path.suffix not in {".md", ".txt"}


def is_text_file(path: Path) -> bool:
    if path.is_dir():
        return False
    if path.name.startswith(".") and path.name not in {".md", ".txt"}:
        return False
    return path.suffix.lower() in TEXT_SUFFIXES or path.name.lower() in {"readme", "readme.md", "readme.txt"}
