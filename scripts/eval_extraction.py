"""Evaluate extraction models on SkillSpan test and (when annotated) internship test.

Modes:
- ``skillspan``: evaluates ``dictionary``, ``bert``, and ``jobbert`` on SkillSpan test
  (once, after all model choices are frozen), reporting exact and partial metrics per
  label and micro, overall and broken down by source (``house``, ``tech``), including
  mean/std across the 3 frozen seeds plus the score of the saved best-dev model.
  Writes ``results/extraction_skillspan.json``.
- ``internship``: evaluates available extractors on human-annotated internship test
  postings (``data/annotations/spans_<annotator>.json``), validating ``text_sha1`` and
  filtering to ``done == true`` and ``split == "test"``, with paired bootstrap 95% CIs
  over postings. If no completed gold annotations exist yet, prints a clear message and
  exits cleanly with code 0. Writes ``results/extraction_internship.json``.
- ``all``: runs both modes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from skillexplorer.extractors import available_extractors, load_extractor
from skillexplorer.metrics import span_scores
from skillexplorer.paths import ANNOTATIONS, MODELS, POSTINGS, RESULTS
from skillexplorer.schema import CharSpan, Extractor, KNOWLEDGE, LABELS, SKILL, TokenSpan, load_postings
from skillexplorer.skillspan import Example, load_skillspan
from skillexplorer.textprep import extract_posting


def _sha1_utf8(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _deserialize_spans(raw_preds: list[list[list]]) -> list[list[TokenSpan]]:
    return [
        [TokenSpan(int(s[0]), int(s[1]), str(s[2])) for s in sent]
        for sent in raw_preds
    ]


def _scores_by_subset(
    examples: Sequence[Example],
    preds: Sequence[Sequence[TokenSpan]],
) -> dict:
    gold = [ex.spans for ex in examples]
    out: dict = {"overall": span_scores(gold, preds), "by_source": {}}
    sources = sorted({ex.source for ex in examples})
    for src in sources:
        idx = [i for i, ex in enumerate(examples) if ex.source == src]
        out["by_source"][src] = span_scores([gold[i] for i in idx], [preds[i] for i in idx])
    return out


def _aggregate_seed_scores(seed_score_list: list[dict]) -> dict:
    """Compute mean and sample std (ddof=1) for every metric across seeds."""
    if not seed_score_list:
        return {}

    def _agg_score_block(blocks: list[dict]) -> dict:
        out = {}
        for match_kind in ("exact", "partial"):
            out[match_kind] = {}
            for label in (*LABELS, "micro"):
                out[match_kind][label] = {}
                for metric in ("precision", "recall", "f1"):
                    vals = np.array([b[match_kind][label][metric] for b in blocks], dtype=float)
                    mean = float(vals.mean())
                    std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                    out[match_kind][label][metric] = {
                        "mean": mean,
                        "std": std,
                    }
        return out

    res = {
        "n_seeds": len(seed_score_list),
        "std_ddof": 1 if len(seed_score_list) > 1 else 0,
        "overall": _agg_score_block([s["overall"] for s in seed_score_list]),
        "by_source": {},
    }
    sources = sorted(seed_score_list[0]["by_source"].keys())
    for src in sources:
        res["by_source"][src] = _agg_score_block([s["by_source"][src] for s in seed_score_list])
    return res


def evaluate_skillspan(
    *,
    models_dir: Path = MODELS,
    seed_preds_path: Path = RESULTS / "extraction_seed_preds.json",
    output_path: Path | None = RESULTS / "extraction_skillspan.json",
    device: str | None = None,
) -> dict:
    test_examples = load_skillspan("test")
    tokens = [ex.tokens for ex in test_examples]

    seed_preds_data = None
    if seed_preds_path.is_file():
        seed_preds_data = json.loads(seed_preds_path.read_text(encoding="utf-8"))

    results: dict = {
        "dataset": "skillspan_test",
        "n_sentences": len(test_examples),
        "source_counts": {
            src: sum(1 for ex in test_examples if ex.source == src)
            for src in sorted({ex.source for ex in test_examples})
        },
        "extractors": {},
    }

    for name in ("dictionary", "bert", "jobbert"):
        if name == "dictionary":
            ext = load_extractor("dictionary", models_dir=models_dir)
            preds = ext.predict(tokens)
            results["extractors"][name] = {
                "saved_model": _scores_by_subset(test_examples, preds),
            }
            continue

        avail = available_extractors(models_dir=models_dir)
        entry: dict = {}
        if name in avail:
            if device is not None:
                from skillexplorer.ner import TransformerExtractor

                ext = TransformerExtractor(models_dir / name, device=device, name=name)
            else:
                ext = load_extractor(name, models_dir=models_dir)
            saved_preds = ext.predict(tokens)
            entry["saved_model"] = _scores_by_subset(test_examples, saved_preds)
        else:
            entry["saved_model"] = None

        if seed_preds_data and name in seed_preds_data.get("encoders", {}):
            enc_info = seed_preds_data["encoders"][name]
            per_seed: dict[str, dict] = {}
            seed_blocks: list[dict] = []
            for seed_str, payload in sorted(enc_info["seeds"].items(), key=lambda kv: int(kv[0])):
                s_preds = _deserialize_spans(payload["predictions"])
                s_scores = _scores_by_subset(test_examples, s_preds)
                per_seed[seed_str] = {
                    "best_dev_f1": payload.get("best_dev_f1"),
                    "best_epoch": payload.get("best_epoch"),
                    "scores": s_scores,
                }
                seed_blocks.append(s_scores)
            entry["best_dev_seed"] = enc_info.get("best_dev_seed")
            entry["seeds_summary"] = _aggregate_seed_scores(seed_blocks)
            entry["per_seed"] = per_seed

        results["extractors"][name] = entry

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    return results


def _per_doc_micro_counts(
    gold_docs: Sequence[Sequence[CharSpan]],
    pred_docs: Sequence[Sequence[CharSpan]],
    match_kind: str = "exact",
) -> np.ndarray:
    """Return array of shape (n_docs, 3) with columns [tp, fp, fn] for micro score."""
    rows = []
    for g, p in zip(gold_docs, pred_docs):
        sc = span_scores([g], [p])[match_kind]["micro"]
        rows.append((int(sc["tp"]), int(sc["fp"]), int(sc["fn"])))
    return np.array(rows, dtype=np.int64)


def _micro_f1_from_counts(counts: np.ndarray) -> np.ndarray:
    """Compute micro F1 along axis=-1 where last dim is (tp, fp, fn)."""
    tp = counts[..., 0].astype(np.float64)
    fp = counts[..., 1].astype(np.float64)
    fn = counts[..., 2].astype(np.float64)
    denom = 2.0 * tp + fp + fn
    return np.where(denom > 0.0, (2.0 * tp) / denom, 0.0)


def bootstrap_ci_over_postings(
    counts_by_extractor: Mapping[str, np.ndarray],
    n_bootstrap: int = 2000,
    seed: int = 42,
    pairs: Sequence[tuple[str, str, str]] = (
        ("jobbert_minus_bert", "jobbert", "bert"),
        ("bert_minus_dictionary", "bert", "dictionary"),
        ("jobbert_minus_dictionary", "jobbert", "dictionary"),
    ),
) -> dict:
    """Paired bootstrap 95% CIs over postings for micro F1 and pairwise differences."""
    if not counts_by_extractor:
        return {"n_bootstrap": n_bootstrap, "seed": seed, "extractors": {}, "differences": {}}

    first = next(iter(counts_by_extractor.values()))
    n_docs = len(first)
    if n_docs == 0:
        return {"n_bootstrap": n_bootstrap, "seed": seed, "extractors": {}, "differences": {}}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_docs, size=(n_bootstrap, n_docs))

    boot_f1: dict[str, np.ndarray] = {}
    ext_ci: dict[str, dict[str, float]] = {}
    for name, counts in counts_by_extractor.items():
        point = float(_micro_f1_from_counts(counts.sum(axis=0)))
        sampled_sums = counts[idx].sum(axis=1)
        f1s = _micro_f1_from_counts(sampled_sums)
        boot_f1[name] = f1s
        lo, hi = np.percentile(f1s, [2.5, 97.5])
        ext_ci[name] = {
            "point": point,
            "ci95_low": float(lo),
            "ci95_high": float(hi),
        }

    diff_ci: dict[str, dict[str, float]] = {}
    for diff_name, a, b in pairs:
        if a in boot_f1 and b in boot_f1:
            point_diff = ext_ci[a]["point"] - ext_ci[b]["point"]
            diffs = boot_f1[a] - boot_f1[b]
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            diff_ci[diff_name] = {
                "point": float(point_diff),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
            }

    return {
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "n_postings": n_docs,
        "extractors": ext_ci,
        "differences": diff_ci,
    }


def _find_annotation_file(annotations_path: Path | None, annotations_dir: Path) -> Path | None:
    if annotations_path is not None:
        return annotations_path if annotations_path.is_file() else None
    if not annotations_dir.is_dir():
        return None
    candidates = sorted(annotations_dir.glob("spans_*.json"))
    if len(candidates) > 1:
        names = ", ".join(c.name for c in candidates)
        raise SystemExit(f"Several annotation files found ({names}). Choose the gold one with --annotations <path>.")
    return candidates[0] if candidates else None


def evaluate_internship(
    *,
    annotations_path: Path | None = None,
    annotations_dir: Path = ANNOTATIONS,
    postings_path: Path = POSTINGS,
    models_dir: Path = MODELS,
    output_path: Path | None = RESULTS / "extraction_internship.json",
    extractors: Mapping[str, Extractor] | None = None,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 42,
    device: str | None = None,
) -> dict | None:
    """Evaluate extractors on human-annotated internship test postings.

    Returns ``None`` (without writing output) if no annotation file or no
    completed (``done == true``) ``split == "test"`` postings are found.
    """
    ann_file = _find_annotation_file(annotations_path, annotations_dir)
    if ann_file is None:
        target = annotations_path if annotations_path is not None else annotations_dir / "spans_<annotator>.json"
        print(
            f"No gold internship span annotations found at {target}. "
            "Human annotations must be created before evaluating the internship test set. Exiting cleanly."
        )
        return None

    ann_data = json.loads(ann_file.read_text(encoding="utf-8"))
    ann_postings = ann_data.get("postings", {})

    test_postings = load_postings(postings_path, split="test")
    by_id = {p.id: p for p in test_postings}

    eval_postings = []
    gold_docs: list[list[CharSpan]] = []
    for pid, entry in sorted(ann_postings.items()):
        if not entry.get("done", False):
            continue
        if pid not in by_id:
            continue
        posting = by_id[pid]
        actual_sha1 = _sha1_utf8(posting.text)
        expected_sha1 = entry.get("text_sha1")
        if expected_sha1 != actual_sha1:
            raise ValueError(
                f"text_sha1 mismatch for posting '{pid}': "
                f"annotation has {expected_sha1!r}, posting text has {actual_sha1!r}"
            )
        spans: list[CharSpan] = []
        for s in entry.get("spans", []):
            start, end, label = int(s["start"]), int(s["end"]), str(s["label"])
            if label not in LABELS:
                continue
            spans.append(CharSpan(start, end, label, posting.text[start:end]))
        eval_postings.append(posting)
        gold_docs.append(sorted(spans))

    if not eval_postings:
        print(
            f"Annotation file {ann_file} has 0 completed (done==true) test-split postings. "
            "Exiting cleanly without writing results."
        )
        return None

    if extractors is None:
        loaded: dict[str, Extractor] = {}
        for name in available_extractors(models_dir=models_dir):
            if device is not None and name != "dictionary":
                from skillexplorer.ner import TransformerExtractor

                loaded[name] = TransformerExtractor(models_dir / name, device=device, name=name)
            else:
                loaded[name] = load_extractor(name, models_dir=models_dir)
        extractors = loaded

    ext_results: dict[str, dict] = {}
    exact_counts: dict[str, np.ndarray] = {}
    partial_counts: dict[str, np.ndarray] = {}

    for name, ext in extractors.items():
        pred_docs = [extract_posting(ext, p) for p in eval_postings]
        ext_results[name] = span_scores(gold_docs, pred_docs)
        exact_counts[name] = _per_doc_micro_counts(gold_docs, pred_docs, match_kind="exact")
        partial_counts[name] = _per_doc_micro_counts(gold_docs, pred_docs, match_kind="partial")

    results = {
        "dataset": "internship_test",
        "annotation_file": str(ann_file),
        "annotator": ann_data.get("annotator"),
        "guideline_version": ann_data.get("guideline_version"),
        "n_postings": len(eval_postings),
        "posting_ids": [p.id for p in eval_postings],
        "extractors": ext_results,
        "bootstrap_95ci": {
            "exact": bootstrap_ci_over_postings(
                exact_counts, n_bootstrap=n_bootstrap, seed=bootstrap_seed
            ),
            "partial": bootstrap_ci_over_postings(
                partial_counts, n_bootstrap=n_bootstrap, seed=bootstrap_seed
            ),
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    return results


def _print_skillspan_summary(res: dict) -> None:
    print(f"\n=== SkillSpan Test ({res['n_sentences']} sentences; {res['source_counts']}) ===")
    for name, data in res["extractors"].items():
        saved = data.get("saved_model")
        if saved:
            ex_m = saved["overall"]["exact"]["micro"]
            pa_m = saved["overall"]["partial"]["micro"]
            ex_sk = saved["overall"]["exact"][SKILL]
            ex_kn = saved["overall"]["exact"][KNOWLEDGE]
            print(
                f"{name:10s} [saved] exact micro F1={ex_m['f1']:.4f} "
                f"(P={ex_m['precision']:.4f} R={ex_m['recall']:.4f} | "
                f"SK={ex_sk['f1']:.4f} KN={ex_kn['f1']:.4f}) "
                f"| partial micro F1={pa_m['f1']:.4f}"
            )
        summary = data.get("seeds_summary")
        if summary:
            ex_m = summary["overall"]["exact"]["micro"]["f1"]
            pa_m = summary["overall"]["partial"]["micro"]["f1"]
            print(
                f"{name:10s} [{summary['n_seeds']} seeds] exact micro F1="
                f"{ex_m['mean']:.4f} +/- {ex_m['std']:.4f} | "
                f"partial micro F1={pa_m['mean']:.4f} +/- {pa_m['std']:.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate skill extractors.")
    parser.add_argument("--mode", choices=["skillspan", "internship", "all"], default="skillspan")
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--postings", type=Path, default=POSTINGS)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.mode in ("skillspan", "all"):
        out = args.output if (args.mode == "skillspan" and args.output) else RESULTS / "extraction_skillspan.json"
        res = evaluate_skillspan(output_path=out, device=args.device)
        _print_skillspan_summary(res)
        print(f"Wrote {out}")

    if args.mode in ("internship", "all"):
        out = args.output if (args.mode == "internship" and args.output) else RESULTS / "extraction_internship.json"
        res = evaluate_internship(
            annotations_path=args.annotations,
            postings_path=args.postings,
            output_path=out,
            n_bootstrap=args.n_bootstrap,
            bootstrap_seed=args.bootstrap_seed,
            device=args.device,
        )
        if res is not None:
            print(f"Wrote {out} ({res['n_postings']} annotated test postings)")


if __name__ == "__main__":
    main()
