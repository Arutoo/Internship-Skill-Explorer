"""Types shared by every component. Change these only with the whole project in mind.

Two offset systems are used:
* token spans: (start, end) token indices, end exclusive, within ONE sentence
* char spans:  (start, end) character offsets, end exclusive, into Posting.text
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Protocol

SKILL = "SKILL"
KNOWLEDGE = "KNOWLEDGE"
LABELS = (SKILL, KNOWLEDGE)


@dataclass(frozen=True, order=True)
class TokenSpan:
    start: int
    end: int
    label: str


@dataclass(frozen=True, order=True)
class CharSpan:
    start: int
    end: int
    label: str
    text: str = ""


@dataclass
class Posting:
    id: str
    title: str
    company: str
    location: str
    text: str
    sentences: list[tuple[int, int]]
    split: str = "dev"
    category: str = ""
    source: str = ""
    source_url: str = ""
    listed_date: str = ""
    meta: dict = field(default_factory=dict)


class Extractor(Protocol):
    """Spans of different labels may overlap; spans of the same label may not."""

    name: str

    def predict(self, sentences: list[list[str]]) -> list[list[TokenSpan]]:
        """One list of TokenSpan per tokenized sentence, in input order."""
        ...


def load_postings(path: Path, split: str | None = None) -> list[Posting]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out = []
    for r in rows:
        r["sentences"] = [tuple(s) for s in r["sentences"]]
        if split is None or r["split"] == split:
            out.append(Posting(**r))
    return out


def save_postings(path: Path, postings: Iterable[Posting]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for p in postings:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
