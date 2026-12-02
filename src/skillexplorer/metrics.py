"""Span-level exact and partial evaluation metrics for skill extraction."""
from __future__ import annotations

from typing import Collection, Protocol, Sequence

from .schema import KNOWLEDGE, LABELS, SKILL


class SpanLike(Protocol):
    start: int
    end: int
    label: str


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """True when two half-open intervals [start, end) share at least one unit."""
    return a[0] < b[1] and b[0] < a[1]


def _max_overlap_matching(
    gold_intervals: list[tuple[int, int]],
    pred_intervals: list[tuple[int, int]],
) -> int:
    """Maximum cardinality one-to-one matching between overlapping intervals."""
    if not gold_intervals or not pred_intervals:
        return 0
    adj: list[list[int]] = [
        [j for j, p in enumerate(pred_intervals) if _overlaps(g, p)]
        for g in gold_intervals
    ]
    match_pred: list[int] = [-1] * len(pred_intervals)

    def _augment(u: int, visited: list[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_pred[v] == -1 or _augment(match_pred[v], visited):
                match_pred[v] = u
                return True
        return False

    matched = 0
    for u in range(len(gold_intervals)):
        if adj[u] and _augment(u, [False] * len(pred_intervals)):
            matched += 1
    return matched


def span_scores(
    gold: Sequence[Collection[SpanLike]],
    pred: Sequence[Collection[SpanLike]],
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Compute exact-match and partial-match span metrics for SKILL, KNOWLEDGE and micro.

    Works with any span objects exposing ``.start``, ``.end`` (half-open ``[start, end)``)
    and ``.label`` (e.g. ``TokenSpan`` or ``CharSpan``).

    Matching definitions (evaluated independently per item in ``gold``/``pred``):
    - **exact**: a predicted span matches a gold span iff ``(start, end, label)`` are
      identical. Duplicate identical spans within the same item are deduplicated.
    - **partial**: a predicted span matches a gold span iff they have the same ``label``
      and their half-open intervals overlap (``g.start < p.end and p.start < g.end``).
      Matching is strictly one-to-one using maximum-cardinality bipartite matching so no
      gold or predicted span is credited more than once.

    Empty inputs or labels with zero gold and zero predicted spans yield 0.0 for
    precision, recall and F1 without raising an error.
    """
    if len(gold) != len(pred):
        raise ValueError(f"gold and pred must have the same length ({len(gold)} != {len(pred)})")

    exact_counts = {label: [0, 0, 0] for label in LABELS}
    partial_counts = {label: [0, 0, 0] for label in LABELS}

    for g_spans, p_spans in zip(gold, pred):
        for label in LABELS:
            g_set = {(s.start, s.end) for s in g_spans if s.label == label and s.start < s.end}
            p_set = {(s.start, s.end) for s in p_spans if s.label == label and s.start < s.end}

            e_tp = len(g_set & p_set)
            e_fp = len(p_set - g_set)
            e_fn = len(g_set - p_set)
            exact_counts[label][0] += e_tp
            exact_counts[label][1] += e_fp
            exact_counts[label][2] += e_fn

            p_tp = _max_overlap_matching(sorted(g_set), sorted(p_set))
            p_fp = len(p_set) - p_tp
            p_fn = len(g_set) - p_tp
            partial_counts[label][0] += p_tp
            partial_counts[label][1] += p_fp
            partial_counts[label][2] += p_fn

    def _pack(counts: dict[str, list[int]]) -> dict[str, dict[str, float | int]]:
        sk = counts[SKILL]
        kn = counts[KNOWLEDGE]
        return {
            SKILL: _prf(*sk),
            KNOWLEDGE: _prf(*kn),
            "micro": _prf(sk[0] + kn[0], sk[1] + kn[1], sk[2] + kn[2]),
        }

    return {
        "exact": _pack(exact_counts),
        "partial": _pack(partial_counts),
    }
