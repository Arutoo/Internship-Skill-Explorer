"""Loader for the released SkillSpan JSON files (official splits)."""
from __future__ import annotations

import json
from dataclasses import dataclass

from .paths import SKILLSPAN
from .schema import KNOWLEDGE, SKILL, TokenSpan


@dataclass
class Example:
    idx: int
    source: str
    tokens: list[str]
    tags_skill: list[str]
    tags_knowledge: list[str]
    spans: list[TokenSpan]


def bio_to_spans(tags: list[str], label: str) -> list[TokenSpan]:
    """A stray I after O opens a span (conlleval behaviour)."""
    out, start = [], None
    for i, t in enumerate([*tags, "O"]):
        if start is not None and t[0] != "I":
            out.append(TokenSpan(start, i, label))
            start = None
        if start is None and t[0] in "BI":
            start = i
    return out


def load_skillspan(split: str) -> list[Example]:
    """split: train, dev or test."""
    raw = (SKILLSPAN / f"{split}.json").read_text(encoding="utf-8")
    try:
        rows = json.loads(raw)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in raw.split("\n") if line.strip()]
    out = []
    for r in rows:
        sk, kn = [t[0] for t in r["tags_skill"]], [t[0] for t in r["tags_knowledge"]]
        spans = sorted(bio_to_spans(sk, SKILL) + bio_to_spans(kn, KNOWLEDGE))
        out.append(Example(r["idx"], r["source"], r["tokens"], sk, kn, spans))
    return out
