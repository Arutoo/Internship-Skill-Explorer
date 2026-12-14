"""Describe the datasets: SkillSpan label distribution, posting lengths, gold span counts and collection skill frequencies."""
from __future__ import annotations

import json
import statistics
from collections import Counter

from skillexplorer.aggregate import skill_frequencies
from skillexplorer.paths import ANNOTATIONS, DATA, POSTINGS, PROCESSED, RESULTS
from skillexplorer.schema import KNOWLEDGE, LABELS, SKILL, CharSpan, load_postings
from skillexplorer.skillspan import load_skillspan

OUT = RESULTS / "dataset_stats.json"


def _summary(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2),
        "min": min(values),
        "max": max(values),
    }


def skillspan_stats() -> dict:
    out: dict = {}
    for split in ("train", "dev", "test"):
        examples = load_skillspan(split)
        spans = Counter()
        lengths: dict[str, list[int]] = {SKILL: [], KNOWLEDGE: []}
        tokens = Counter()
        no_spans = 0
        by_source: dict[str, Counter] = {}
        for ex in examples:
            if not ex.spans:
                no_spans += 1
            src = by_source.setdefault(ex.source, Counter())
            src["sentences"] += 1
            for sp in ex.spans:
                spans[sp.label] += 1
                src[sp.label] += 1
                lengths[sp.label].append(sp.end - sp.start)
            tokens["total"] += len(ex.tokens)
            tokens["skill_tagged"] += sum(1 for t in ex.tags_skill if t != "O")
            tokens["knowledge_tagged"] += sum(1 for t in ex.tags_knowledge if t != "O")
        out[split] = {
            "sentences": len(examples),
            "sentences_without_spans": no_spans,
            "tokens": tokens["total"],
            "spans": {label: spans[label] for label in LABELS},
            "mean_span_tokens": {label: round(statistics.mean(lengths[label]), 2) for label in LABELS},
            "token_share_inside_span": {
                SKILL: round(tokens["skill_tagged"] / tokens["total"], 4),
                KNOWLEDGE: round(tokens["knowledge_tagged"] / tokens["total"], 4),
            },
            "by_source": {name: dict(counter) for name, counter in sorted(by_source.items())},
        }
    return out


def postings_stats(postings) -> dict:
    out: dict = {}
    for split in ("dev", "test", "all"):
        subset = [p for p in postings if split == "all" or p.split == split]
        words = [len(p.text.split()) for p in subset]
        sents = [len(p.sentences) for p in subset]
        out[split] = {
            "postings": len(subset),
            "categories": dict(Counter(p.category for p in subset)),
            "words_per_posting": _summary(words),
            "sentences_per_posting": _summary(sents),
            "listed_dates": [min(p.listed_date for p in subset), max(p.listed_date for p in subset)]
            if subset and all(p.listed_date for p in subset)
            else None,
        }
    return out


def gold_stats(postings_by_id) -> dict:
    data = json.loads((ANNOTATIONS / "spans_a1.json").read_text(encoding="utf-8"))
    counts = Counter()
    words: dict[str, list[int]] = {SKILL: [], KNOWLEDGE: []}
    per_posting: list[int] = []
    nested = 0
    for pid, rec in data["postings"].items():
        text = postings_by_id[pid].text
        spans = rec["spans"]
        per_posting.append(len(spans))
        for sp in spans:
            counts[sp["label"]] += 1
            words[sp["label"]].append(len(text[sp["start"]:sp["end"]].split()))
        skills = [(s["start"], s["end"]) for s in spans if s["label"] == SKILL]
        for s in spans:
            if s["label"] == KNOWLEDGE and any(a <= s["start"] and s["end"] <= b for a, b in skills):
                nested += 1
    return {
        "postings": len(data["postings"]),
        "spans": {label: counts[label] for label in LABELS},
        "spans_per_posting": _summary(per_posting),
        "mean_span_words": {label: round(statistics.mean(words[label]), 2) for label in LABELS},
        "knowledge_nested_in_skill": nested,
    }


def relevance_stats() -> dict:
    judgments = json.loads((ANNOTATIONS / "relevance_a1.json").read_text(encoding="utf-8"))
    queries = {q["id"]: q for q in json.loads((DATA / "queries.json").read_text(encoding="utf-8"))}
    test = {qid: j for qid, j in judgments.items() if queries[qid]["split"] == "test"}
    pairs = sum(len(j) for j in test.values())
    relevant = sum(sum(int(v) for v in j.values()) for j in test.values())
    return {
        "test_queries": len(test),
        "pairs": pairs,
        "relevant": relevant,
        "pool_size_per_query": _summary([len(j) for j in test.values()]),
        "relevant_per_query": _summary([sum(int(v) for v in j.values()) for j in test.values()]),
    }


def collection_frequencies(postings, extractor: str = "jobbert", top: int = 15) -> dict:
    spans: dict[str, list[CharSpan]] = {}
    with open(PROCESSED / f"predictions_{extractor}.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            spans[rec["posting_id"]] = [
                CharSpan(s["start"], s["end"], s["label"], s.get("text", "")) for s in rec["spans"]
            ]
    out: dict = {"extractor": extractor, "postings": len(postings)}
    for label in LABELS:
        freqs = skill_frequencies(postings, spans, label=label)
        out[label] = [
            {"skill": sf.display_name, "postings": sf.count, "share": round(sf.proportion, 4)}
            for sf in freqs[:top]
        ]
        out[f"distinct_{label}"] = len(freqs)
    return out


def main() -> int:
    postings = load_postings(POSTINGS)
    by_id = {p.id: p for p in postings}
    result = {
        "skillspan": skillspan_stats(),
        "postings": postings_stats(postings),
        "internship_gold": gold_stats(by_id),
        "relevance": relevance_stats(),
        "collection_frequencies": collection_frequencies(postings),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
