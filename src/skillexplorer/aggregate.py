"""Skill frequency aggregation (counted once per posting) and career-exploration skill gap."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .normalize import DEFAULT_ALIASES_PATH, canonical, clean_surface
from .schema import CharSpan, Posting


@dataclass(frozen=True)
class Evidence:
    posting_id: str
    title: str
    company: str
    sentence: str
    surface: str
    label: str
    source_url: str = ""
    listed_date: str = ""


@dataclass(frozen=True)
class SkillFrequency:
    canonical: str
    display_name: str
    count: int
    proportion: float
    examples: list[Evidence] = field(default_factory=list)
    surface_forms: tuple[str, ...] = ()


@dataclass(frozen=True)
class SkillGapItem:
    canonical: str
    display_name: str
    count: int
    examples: list[Evidence] = field(default_factory=list)


@dataclass(frozen=True)
class SkillGapResult:
    matched: list[SkillGapItem]
    additional: list[SkillGapItem]
    user_only: list[str]

    @property
    def matched_skills(self) -> list[str]:
        return [item.canonical for item in self.matched]

    @property
    def additional_skills(self) -> list[str]:
        return [item.canonical for item in self.additional]


def _span_surface(posting: Posting | None, span: CharSpan) -> str:
    if span.text:
        return span.text
    if posting is not None and 0 <= span.start < span.end <= len(posting.text):
        return posting.text[span.start:span.end]
    return ""


def _containing_sentence(posting: Posting, span: CharSpan) -> str:
    for s, e in posting.sentences:
        if s <= span.start < e or (span.start < e and span.end > s):
            return posting.text[s:e]
    if 0 <= span.start < span.end <= len(posting.text):
        lo = max(0, span.start - 60)
        hi = min(len(posting.text), span.end + 60)
        return posting.text[lo:hi].strip()
    return posting.text


def _choose_display_name(surface_counts: Counter[str], canon: str) -> str:
    if not surface_counts:
        return canon

    canon_cased = any(ch.isupper() for ch in canon)

    def _sort_key(item: tuple[str, int]) -> tuple[int, int, int, str]:
        surf, cnt = item
        matches_canon = 1 if (canon_cased and surf == canon) else 0
        has_upper = 1 if any(ch.isupper() for ch in surf) else 0
        return (-cnt, -matches_canon, -has_upper, surf.lower())

    return min(surface_counts.items(), key=_sort_key)[0]


def skill_frequencies(
    postings: Sequence[Posting],
    spans_by_posting: Mapping[str, Sequence[CharSpan]],
    label: str | None = None,
    *,
    aliases_path: Path = DEFAULT_ALIASES_PATH,
) -> list[SkillFrequency]:
    """Count how many postings mention each canonical skill (at most once per posting)."""
    total = len(postings)
    if total == 0:
        return []

    posting_hits: dict[str, set[str]] = defaultdict(set)
    surface_counts: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[str, list[Evidence]] = defaultdict(list)
    seen_evidence: dict[str, set[tuple[str, str]]] = defaultdict(set)

    for posting in postings:
        for span in spans_by_posting.get(posting.id, ()):
            if label is not None and span.label != label:
                continue
            raw_surface = _span_surface(posting, span)
            cleaned = clean_surface(raw_surface)
            canon = canonical(cleaned, span.label, aliases_path=aliases_path)
            if not canon:
                continue

            posting_hits[canon].add(posting.id)
            if cleaned:
                surface_counts[canon][cleaned] += 1

            sentence = _containing_sentence(posting, span)
            ev_key = (posting.id, sentence)
            if ev_key not in seen_evidence[canon]:
                seen_evidence[canon].add(ev_key)
                examples[canon].append(
                    Evidence(
                        posting_id=posting.id,
                        title=posting.title,
                        company=posting.company,
                        sentence=sentence,
                        surface=cleaned or raw_surface,
                        label=span.label,
                        source_url=posting.source_url,
                        listed_date=posting.listed_date,
                    )
                )

    results: list[SkillFrequency] = []
    for canon, pids in posting_hits.items():
        count = len(pids)
        display_name = _choose_display_name(surface_counts[canon], canon)
        ordered_surfaces = tuple(
            surf
            for surf, _ in sorted(
                surface_counts[canon].items(),
                key=lambda kv: (-kv[1], kv[0].lower()),
            )
        )
        results.append(
            SkillFrequency(
                canonical=canon,
                display_name=display_name,
                count=count,
                proportion=count / total,
                examples=examples[canon],
                surface_forms=ordered_surfaces,
            )
        )

    results.sort(key=lambda sf: (-sf.count, sf.display_name.lower(), sf.canonical.lower()))
    return results


def parse_user_skills(user_skills: Iterable[str] | str) -> list[str]:
    """Parse comma/newline-separated string or iterable of skill strings."""
    if isinstance(user_skills, str):
        parts = [part.strip() for chunk in user_skills.splitlines() for part in chunk.split(",")]
    else:
        parts = [str(item).strip() for item in user_skills]
    return [p for p in parts if p]


def skill_gap(
    user_skills: Iterable[str] | str,
    spans: Sequence[CharSpan] | Mapping[str, Sequence[CharSpan]],
    *,
    postings: Sequence[Posting] | None = None,
    label: str | None = None,
    aliases_path: Path = DEFAULT_ALIASES_PATH,
) -> SkillGapResult:
    """Compare user-listed skills against canonical skills in one or more postings.

    Returns matched skills, additional skills mentioned in the posting(s) that the user
    did not list, and user-listed skills that did not appear in the posting(s).
    """
    user_canon_order: list[str] = []
    user_canon_set: set[str] = set()
    for raw in parse_user_skills(user_skills):
        canon = canonical(raw, label or "", aliases_path=aliases_path)
        if canon and canon not in user_canon_set:
            user_canon_set.add(canon)
            user_canon_order.append(canon)

    if isinstance(spans, Mapping):
        if postings is not None:
            freqs = skill_frequencies(postings, spans, label=label, aliases_path=aliases_path)
            items = [
                SkillGapItem(
                    canonical=sf.canonical,
                    display_name=sf.display_name,
                    count=sf.count,
                    examples=sf.examples,
                )
                for sf in freqs
            ]
        else:
            posting_hits: dict[str, set[str]] = defaultdict(set)
            surface_counts: dict[str, Counter[str]] = defaultdict(Counter)
            for pid, pspans in spans.items():
                for sp in pspans:
                    if label is not None and sp.label != label:
                        continue
                    cleaned = clean_surface(sp.text)
                    canon = canonical(cleaned, sp.label, aliases_path=aliases_path)
                    if not canon:
                        continue
                    posting_hits[canon].add(pid)
                    if cleaned:
                        surface_counts[canon][cleaned] += 1
            items = [
                SkillGapItem(
                    canonical=canon,
                    display_name=_choose_display_name(surface_counts[canon], canon),
                    count=len(pids),
                    examples=[],
                )
                for canon, pids in posting_hits.items()
            ]
            items.sort(key=lambda it: (-it.count, it.display_name.lower(), it.canonical.lower()))
    else:
        surface_counts_flat: dict[str, Counter[str]] = defaultdict(Counter)
        mention_counts: Counter[str] = Counter()
        for sp in spans:
            if label is not None and sp.label != label:
                continue
            cleaned = clean_surface(sp.text)
            canon = canonical(cleaned, sp.label, aliases_path=aliases_path)
            if not canon:
                continue
            mention_counts[canon] += 1
            if cleaned:
                surface_counts_flat[canon][cleaned] += 1
        items = [
            SkillGapItem(
                canonical=canon,
                display_name=_choose_display_name(surface_counts_flat[canon], canon),
                count=cnt,
                examples=[],
            )
            for canon, cnt in mention_counts.items()
        ]
        items.sort(key=lambda it: (-it.count, it.display_name.lower(), it.canonical.lower()))

    matched: list[SkillGapItem] = []
    additional: list[SkillGapItem] = []
    posting_canons: set[str] = set()

    for item in items:
        posting_canons.add(item.canonical)
        if item.canonical in user_canon_set:
            matched.append(item)
        else:
            additional.append(item)

    user_only = [u for u in user_canon_order if u not in posting_canons]
    return SkillGapResult(matched=matched, additional=additional, user_only=user_only)
