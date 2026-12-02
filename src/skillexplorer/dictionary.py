"""Dictionary-based skill extractor using spaCy PhraseMatcher."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import spacy
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc

from .paths import DATA
from .schema import LABELS, TokenSpan
from .textprep import tokenize

DEFAULT_DICTIONARY = DATA / "dictionary" / "skills.csv"

CASE_SENSITIVE_TERMS: frozenset[str] = frozenset({
    "access",
    "ant",
    "apex",
    "beam",
    "cad",
    "chef",
    "crm",
    "dart",
    "dash",
    "eda",
    "erp",
    "excel",
    "flux",
    "gis",
    "glue",
    "hive",
    "iam",
    "ide",
    "less",
    "make",
    "mesh",
    "nest",
    "next",
    "pig",
    "pki",
    "rag",
    "ray",
    "rest",
    "rust",
    "salt",
    "sap",
    "sas",
    "shell",
    "spark",
    "spring",
    "storm",
    "swift",
    "teams",
    "unity",
    "vault",
    "word",
})


def _is_case_sensitive(tokens: list[str]) -> bool:
    if len(tokens) != 1:
        return False
    tok = tokens[0]
    if tok.isalpha() and len(tok) <= 2:
        return True
    return tok.lower() in CASE_SENSITIVE_TERMS


def _resolve_longest(spans: list[tuple[int, int]], label: str) -> list[TokenSpan]:
    """Longest-match-wins non-overlapping selection for a single label."""
    unique = set(spans)
    ordered = sorted(unique, key=lambda s: (-(s[1] - s[0]), s[0]))
    kept: list[tuple[int, int]] = []
    for start, end in ordered:
        if any(start < ke and ks < end for ks, ke in kept):
            continue
        kept.append((start, end))
    return [TokenSpan(start, end, label) for start, end in kept]


def load_dictionary(path: Path = DEFAULT_DICTIONARY) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            term = (row.get("term") or "").strip()
            label = (row.get("label") or "").strip()
            if term and label in LABELS:
                entries.append((term, label))
    return entries


class DictionaryExtractor:
    """PhraseMatcher-based baseline extractor over tokenized sentences."""

    name: str = "dictionary"

    def __init__(
        self,
        csv_path: Path | str | None = None,
        entries: Iterable[tuple[str, str]] | None = None,
    ) -> None:
        if entries is None:
            path = Path(csv_path) if csv_path is not None else DEFAULT_DICTIONARY
            entries = load_dictionary(path)

        self._nlp = spacy.blank("en")
        vocab = self._nlp.vocab
        self._ci_matcher = PhraseMatcher(vocab, attr="LOWER")
        self._cs_matcher = PhraseMatcher(vocab, attr="ORTH")

        ci_patterns: dict[str, list[Doc]] = {label: [] for label in LABELS}
        cs_patterns: dict[str, list[Doc]] = {label: [] for label in LABELS}

        for term, label in entries:
            if label not in LABELS:
                continue
            words = [term[a:b] for a, b in tokenize(term)]
            if not words:
                continue
            doc = Doc(vocab, words=words)
            if _is_case_sensitive(words):
                cs_patterns[label].append(doc)
            else:
                ci_patterns[label].append(doc)

        for label in LABELS:
            if ci_patterns[label]:
                self._ci_matcher.add(label, ci_patterns[label])
            if cs_patterns[label]:
                self._cs_matcher.add(label, cs_patterns[label])

    def predict(self, sentences: list[list[str]]) -> list[list[TokenSpan]]:
        vocab = self._nlp.vocab
        results: list[list[TokenSpan]] = []
        for tokens in sentences:
            if not tokens:
                results.append([])
                continue
            doc = Doc(vocab, words=tokens)
            by_label: dict[str, list[tuple[int, int]]] = {label: [] for label in LABELS}
            for matcher in (self._ci_matcher, self._cs_matcher):
                for match_id, start, end in matcher(doc):
                    label = vocab.strings[match_id]
                    by_label[label].append((start, end))

            sent_spans: list[TokenSpan] = []
            for label in LABELS:
                if by_label[label]:
                    sent_spans.extend(_resolve_longest(by_label[label], label))
            results.append(sorted(sent_spans))
        return results
