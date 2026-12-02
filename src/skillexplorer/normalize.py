"""Canonicalization and alias mapping for extracted skills and knowledge terms."""
from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

from .paths import DATA

DEFAULT_ALIASES_PATH = DATA / "dictionary" / "aliases.csv"

_LEAD_PUNCT = set(",;:!?()[]{}\"'“”‘’/\\|-–—•·*`~@^&_=<>")
_TRAIL_PUNCT = _LEAD_PUNCT | {"."}
_FUNCTION_WORDS = frozenset("a an and as at by for from in into of on or the to with your you our we".split())
_SPACE = re.compile(r"\s+")
_DOT_NET = re.compile(r"^\.\s*net\b", re.I)


def clean_surface(surface: str) -> str:
    """Trim whitespace and outer punctuation while keeping C++, C#, .NET intact."""
    s = _SPACE.sub(" ", surface or "").strip()
    if not s:
        return ""
    while s:
        changed = False
        if s[0].isspace() or s[0] in _LEAD_PUNCT:
            s = s[1:]
            changed = True
        elif s[0] == "." and not _DOT_NET.match(s) and (len(s) == 1 or not s[1].isalnum()):
            s = s[1:]
            changed = True
        if not s:
            break
        if s[-1].isspace() or s[-1] in _TRAIL_PUNCT:
            s = s[:-1]
            changed = True
        if not changed:
            break
    return _SPACE.sub(" ", s).strip()


@lru_cache(maxsize=8)
def load_aliases(path: Path = DEFAULT_ALIASES_PATH) -> dict[str, str]:
    """Load lowercase alias -> canonical mapping from CSV."""
    aliases: dict[str, str] = {}
    if not path.exists():
        return aliases
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            alias = clean_surface(row.get("alias") or "").lower()
            canon = (row.get("canonical") or "").strip()
            if alias and canon:
                aliases[alias] = canon
    return aliases


def known_canonicals(path: Path = DEFAULT_ALIASES_PATH) -> frozenset[str]:
    """Return the set of canonical names defined in aliases.csv."""
    return frozenset(load_aliases(path).values())


def canonical(surface: str, label: str = "", *, aliases_path: Path = DEFAULT_ALIASES_PATH) -> str:
    """Map known aliases case-insensitively; unknown phrases stay visible in trimmed lowercase."""
    cleaned = clean_surface(surface)
    if not cleaned:
        return ""
    key = cleaned.lower()
    if all(w in _FUNCTION_WORDS for w in key.split()):
        return ""
    aliases = load_aliases(aliases_path)
    if key in aliases:
        return aliases[key]
    return key
