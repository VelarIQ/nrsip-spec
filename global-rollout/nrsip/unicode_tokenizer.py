"""Unicode-aware lightweight tokenizer and stop-word filter."""

from __future__ import annotations

import re
from typing import Iterable, List

_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

_STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were", "be", "been",
    "in", "on", "at", "for", "to", "of", "from", "by", "with", "without", "as", "it",
    "its", "this", "that", "these", "those", "there", "here", "which", "what", "who",
    "when", "where", "why", "how", "and", "or", "if", "else", "also", "not", "only",
}


def is_stop_word(token: str) -> bool:
    return (token or "").strip().lower() in _STOP_WORDS


def tokenize(text: str) -> List[str]:
    if not text:
        return []
    words = _TOKEN_RE.findall(text.lower())
    return [w for w in words if w and w not in _STOP_WORDS]


def remove_stopwords(tokens: Iterable[str]) -> List[str]:
    return [t for t in tokens if not is_stop_word(t)]

