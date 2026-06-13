"""Small shared helpers."""
from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Iterator

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "for", "to", "is", "are",
    "was", "were", "what", "why", "how", "when", "who", "which", "did", "does",
    "do", "this", "that", "it", "its", "with", "from", "behind", "about",
    "still", "valid",
}


def split_identifier(token: str) -> list[str]:
    """fooBarBaz / foo_bar_baz -> [foo, bar, baz]."""
    spaced = _CAMEL_RE.sub(r"\1 \2", token).replace("_", " ").replace("-", " ")
    return [t for t in spaced.lower().split() if t]


def tokenize(text: str) -> Iterator[str]:
    for raw in _IDENT_RE.findall(text):
        low = raw.lower()
        yield low
        parts = split_identifier(raw)
        if len(parts) > 1:
            yield from parts


def query_terms(text: str) -> list[str]:
    """Content-bearing terms of a natural-language query (for lexical boost)."""
    seen: list[str] = []
    for tok in tokenize(text):
        if len(tok) > 2 and tok not in _STOPWORDS and tok not in seen:
            seen.append(tok)
    return seen


def is_ignored(rel_path: str, patterns: list[str]) -> bool:
    parts = Path(rel_path).parts
    for pat in patterns:
        if any(fnmatch.fnmatch(part, pat) for part in parts):
            return True
        if fnmatch.fnmatch(rel_path, pat):
            return True
    return False


def discover_files(
    repo: Path, *, ignore: list[str], extensions: list[str], max_file_kb: int
) -> list[Path]:
    repo = Path(repo)
    exts = set(extensions)
    found: list[Path] = []
    for p in sorted(repo.rglob("*")):
        if not p.is_file() or p.suffix not in exts:
            continue
        rel = p.relative_to(repo).as_posix()
        if is_ignored(rel, ignore):
            continue
        try:
            if p.stat().st_size > max_file_kb * 1024:
                continue
        except OSError:
            continue
        found.append(p)
    return found


def read_text_safe(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def truncate(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]
