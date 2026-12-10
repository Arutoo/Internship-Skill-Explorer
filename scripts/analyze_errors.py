"""Error analysis on the internship test set. Writes results/error_analysis.json.

Extraction: every predicted and gold span of each transformer model is put in one category
(exact, boundary, wrong label, spurious or missed). Retrieval: per-query wins and losses
of Sentence-BERT against document TF-IDF, with the judged top 5 of each.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from skillexplorer.extractors import load_extractor
from skillexplorer.paths import ANNOTATIONS, POSTINGS, RESULTS
from skillexplorer.schema import load_postings
from skillexplorer.textprep import extract_posting

LABELS = ("SKILL", "KNOWLEDGE")


def overlaps(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def boundary_kind(pred, gold) -> str:
    if pred[0] <= gold[0] and pred[1] >= gold[1]:
        return "too_long"
    if pred[0] >= gold[0] and pred[1] <= gold[1]:
        return "too_short"
    return "shifted"


def sentence_of(posting, pos) -> int:
    for i, (a, b) in enumerate(posting.sentences):
        if a <= pos < b:
            return i
    return -1


def analyze_extractor(name, postings, gold_by_id, n_examples):
    ext = load_extractor(name)
    pred_cat = {lab: Counter() for lab in LABELS}
    gold_cat = {lab: Counter() for lab in LABELS}
    boundary = {lab: Counter() for lab in LABELS}
    spurious_where = {lab: Counter() for lab in LABELS}
    spurious_texts = {lab: Counter() for lab in LABELS}
    missed_texts = {lab: Counter() for lab in LABELS}
    examples = {"boundary": [], "wrong_label": [], "spurious_unlabeled_sentence": [], "missed": []}
    len_pred = {lab: [] for lab in LABELS}
    len_gold = {lab: [] for lab in LABELS}
    gold_text_set = {lab: Counter() for lab in LABELS}
    for p in postings:
        for s in gold_by_id[p.id]:
            gold_text_set[s[2]][p.text[s[0]:s[1]].lower()] += 1

    for p in postings:
        gold = gold_by_id[p.id]
        pred = [(s.start, s.end, s.label) for s in extract_posting(ext, p)]
        gold_set, pred_set = set(gold), set(pred)
        labeled_sents = {sentence_of(p, g[0]) for g in gold}
        for s in pred:
            lab = s[2]
            len_pred[lab].append(len(p.text[s[0]:s[1]].split()))
            if s in gold_set:
                pred_cat[lab]["exact"] += 1
                continue
            same = [g for g in gold if g[2] == lab and overlaps(s, g)]
            other = [g for g in gold if g[2] != lab and overlaps(s, g)]
            if same:
                pred_cat[lab]["boundary"] += 1
                boundary[lab][boundary_kind(s, same[0])] += 1
                if len(examples["boundary"]) < n_examples:
                    examples["boundary"].append({"posting": p.id, "label": lab, "pred": p.text[s[0]:s[1]],
                                                 "gold": p.text[same[0][0]:same[0][1]]})
            elif other:
                pred_cat[lab]["wrong_label"] += 1
                if any(g[0] <= s[0] and s[1] <= g[1] for g in other):
                    pred_cat[lab]["wrong_label_nested_inside_gold"] += 1
                if len(examples["wrong_label"]) < n_examples:
                    examples["wrong_label"].append({"posting": p.id, "pred_label": lab, "pred": p.text[s[0]:s[1]],
                                                    "gold_label": other[0][2],
                                                    "gold": p.text[other[0][0]:other[0][1]]})
            else:
                pred_cat[lab]["spurious"] += 1
                text = p.text[s[0]:s[1]]
                spurious_texts[lab][text.lower()] += 1
                if sentence_of(p, s[0]) in labeled_sents:
                    spurious_where[lab]["sentence_has_gold_spans"] += 1
                else:
                    spurious_where[lab]["sentence_has_no_gold_spans"] += 1
                    if len(examples["spurious_unlabeled_sentence"]) < n_examples:
                        a, b = p.sentences[sentence_of(p, s[0])]
                        examples["spurious_unlabeled_sentence"].append(
                            {"posting": p.id, "label": lab, "pred": text, "sentence": p.text[a:b][:300]})
                if gold_text_set[lab][text.lower()]:
                    spurious_where[lab]["same_text_is_gold_elsewhere"] += 1
        for g in gold:
            lab = g[2]
            len_gold[lab].append(len(p.text[g[0]:g[1]].split()))
            if g in pred_set:
                gold_cat[lab]["exact"] += 1
            elif any(s[2] == lab and overlaps(s, g) for s in pred):
                gold_cat[lab]["boundary"] += 1
            elif any(overlaps(s, g) for s in pred):
                gold_cat[lab]["wrong_label"] += 1
            else:
                gold_cat[lab]["missed"] += 1
                missed_texts[lab][p.text[g[0]:g[1]]] += 1
                if len(examples["missed"]) < n_examples:
                    examples["missed"].append({"posting": p.id, "label": lab, "gold": p.text[g[0]:g[1]]})

    def mean(xs):
        return round(sum(xs) / len(xs), 2) if xs else None

    return {
        "predicted_spans": {lab: dict(pred_cat[lab]) for lab in LABELS},
        "gold_spans": {lab: dict(gold_cat[lab]) for lab in LABELS},
        "boundary_errors": {lab: dict(boundary[lab]) for lab in LABELS},
        "spurious_location": {lab: dict(spurious_where[lab]) for lab in LABELS},
        "mean_words": {lab: {"pred": mean(len_pred[lab]), "gold": mean(len_gold[lab])} for lab in LABELS},
        "top_spurious": {lab: spurious_texts[lab].most_common(15) for lab in LABELS},
        "top_missed": {lab: missed_texts[lab].most_common(15) for lab in LABELS},
        "examples": examples,
    }


def analyze_retrieval(annotator: str):
    runs = json.loads((RESULTS / "retrieval_runs.json").read_text(encoding="utf-8"))
    judg = json.loads((ANNOTATIONS / f"relevance_{annotator}.json").read_text(encoding="utf-8"))
    titles = {p.id: p.title for p in load_postings(POSTINGS, split=None)}
    by = {}
    for r in runs["runs"]:
        if r["split"] == "test":
            by.setdefault(r["query_id"], {"query": r["query"]})[r["system"]] = r["ranked_ids"]
    out = {"wins": 0, "losses": 0, "ties": 0, "queries": {}}
    for qid in sorted(by):
        q = by[qid]
        rel = judg.get(qid, {})
        p5 = {s: sum(rel.get(pid, 0) for pid in q[s]) / 5 for s in ("tfidf_doc", "sbert")}
        diff = p5["sbert"] - p5["tfidf_doc"]
        out["wins" if diff > 0 else "losses" if diff < 0 else "ties"] += 1
        out["queries"][qid] = {
            "query": q["query"], "p5": p5,
            "sbert_top5": [[titles.get(pid, pid), rel.get(pid)] for pid in q["sbert"]],
            "tfidf_doc_top5": [[titles.get(pid, pid), rel.get(pid)] for pid in q["tfidf_doc"]],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", type=Path, default=ANNOTATIONS / "spans_a1.json")
    ap.add_argument("--relevance-annotator", default="a1")
    ap.add_argument("--extractors", nargs="+", default=["jobbert", "bert"])
    ap.add_argument("--examples", type=int, default=12)
    args = ap.parse_args()

    ann = json.loads(args.annotations.read_text(encoding="utf-8"))["postings"]
    postings = [p for p in load_postings(POSTINGS, split="test") if ann.get(p.id, {}).get("done")]
    gold_by_id = {p.id: [(s["start"], s["end"], s["label"]) for s in ann[p.id]["spans"]] for p in postings}

    result = {
        "annotation_file": str(args.annotations),
        "n_postings": len(postings),
        "extraction": {name: analyze_extractor(name, postings, gold_by_id, args.examples) for name in args.extractors},
        "retrieval_sbert_vs_tfidf_doc": analyze_retrieval(args.relevance_annotator),
    }
    out = RESULTS / "error_analysis.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
