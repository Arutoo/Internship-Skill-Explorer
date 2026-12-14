"""Evaluate retrieval runs against human relevance judgments (P@5, MRR@5, nDCG@5 + paired bootstrap 95% CI)."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

import math

import numpy as np

from skillexplorer.paths import ANNOTATIONS, RESULTS
from skillexplorer.retrieval import RETRIEVER_NAMES

DEFAULT_RUNS = RESULTS / "retrieval_runs.json"
DEFAULT_SCORES_OUT = RESULTS / "retrieval_scores.json"


def _write_json_atomic(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + ".", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def precision_at_k(ranked_ids: Sequence[str], query_judgments: Mapping[str, int], k: int = 5) -> float:
    """Compute P@k (number of relevant items in top-k divided by k)."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = list(ranked_ids)[:k]
    rel = sum(1 for pid in top if int(query_judgments[pid]) == 1)
    return rel / float(k)


def reciprocal_rank_at_k(ranked_ids: Sequence[str], query_judgments: Mapping[str, int], k: int = 5) -> float:
    """Compute RR@k: 1/rank of the first relevant item in the top-k, or 0 if none is relevant."""
    if k <= 0:
        raise ValueError("k must be positive")
    for rank, pid in enumerate(list(ranked_ids)[:k], start=1):
        if int(query_judgments[pid]) == 1:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], query_judgments: Mapping[str, int], k: int = 5) -> float:
    """Compute binary nDCG@k; the ideal ranking uses every posting judged relevant for the query."""
    if k <= 0:
        raise ValueError("k must be positive")
    dcg = sum(
        1.0 / math.log2(i + 2)
        for i, pid in enumerate(list(ranked_ids)[:k])
        if int(query_judgments[pid]) == 1
    )
    n_relevant = sum(1 for v in query_judgments.values() if int(v) == 1)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(n_relevant, k)))
    return dcg / ideal if ideal > 0 else 0.0


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Paired bootstrap confidence interval for mean(scores_a - scores_b)."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have the same length")
    n = len(scores_a)
    if n == 0:
        raise ValueError("Cannot compute bootstrap CI on empty arrays")
    diffs = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    observed = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = diffs[idx].mean(axis=1)
    lo_pct = 100.0 * (alpha / 2.0)
    hi_pct = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(boot_means, [lo_pct, hi_pct])
    return {
        "diff": round(observed, 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "n_queries": n,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }


def find_unjudged_top_k(
    runs_payload: Mapping,
    judgments: Mapping[str, Mapping[str, int]],
    *,
    k: int = 5,
) -> dict[str, list[str]]:
    """Return {query_id: [missing_posting_id, ...]} for any top-k retrieved posting lacking a 0/1 judgment."""
    needed: dict[str, set[str]] = {}
    for run in runs_payload.get("runs", []):
        qid = run["query_id"]
        bucket = needed.setdefault(qid, set())
        for pid in run["ranked_ids"][:k]:
            bucket.add(str(pid))

    unjudged: dict[str, list[str]] = {}
    query_order = [q["id"] for q in runs_payload.get("queries", [])]
    seen_qids = set(query_order)
    for qid in needed:
        if qid not in seen_qids:
            query_order.append(qid)

    for qid in query_order:
        q_judged = judgments.get(qid, {})
        missing = sorted(
            pid for pid in needed.get(qid, set()) if pid not in q_judged or q_judged[pid] not in (0, 1)
        )
        if missing:
            unjudged[qid] = missing
    return unjudged


def evaluate_runs(
    runs_payload: Mapping,
    judgments: Mapping[str, Mapping[str, int]],
    *,
    k: int = 5,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict:
    """Evaluate retrieval runs per split (test and dev separately).

    Refuses to score any query with unjudged top-k postings and lists them in `unjudged`.
    Aggregate split metrics and bootstrap CIs are computed only when every query in the split is judged.
    """
    queries = list(runs_payload.get("queries", []))
    systems = list(runs_payload.get("systems", {}).keys()) or list(RETRIEVER_NAMES)
    run_lookup: dict[tuple[str, str], dict] = {
        (r["system"], r["query_id"]): r for r in runs_payload.get("runs", [])
    }

    unjudged_all = find_unjudged_top_k(runs_payload, judgments, k=k)

    splits_out: dict[str, dict] = {}
    for split_name in ("test", "dev"):
        split_queries = [q for q in queries if q.get("split") == split_name]
        split_qids = [q["id"] for q in split_queries]
        split_unjudged = {qid: unjudged_all[qid] for qid in split_qids if qid in unjudged_all}
        scored_qids = [qid for qid in split_qids if qid not in split_unjudged]

        per_query: dict[str, dict] = {}
        for qid in scored_qids:
            q_judged = judgments[qid]
            sys_p_at_k: dict[str, float] = {}
            sys_rel_at_k: dict[str, int] = {}
            sys_rr_at_k: dict[str, float] = {}
            sys_ndcg_at_k: dict[str, float] = {}
            pooled_top_k: set[str] = set()
            for sys_name in systems:
                rec = run_lookup.get((sys_name, qid))
                ranked = rec["ranked_ids"][:k] if rec is not None else []
                pooled_top_k.update(ranked)
                rel_count = sum(1 for pid in ranked if int(q_judged[pid]) == 1)
                sys_rel_at_k[sys_name] = rel_count
                sys_p_at_k[sys_name] = round(precision_at_k(ranked, q_judged, k=k), 6)
                sys_rr_at_k[sys_name] = round(reciprocal_rank_at_k(ranked, q_judged, k=k), 6)
                sys_ndcg_at_k[sys_name] = round(ndcg_at_k(ranked, q_judged, k=k), 6)

            relevant_found = sum(1 for pid in pooled_top_k if int(q_judged[pid]) == 1)
            per_query[qid] = {
                "relevant_found": relevant_found,
                "relevant_at_k": sys_rel_at_k,
                f"p_at_{k}": sys_p_at_k,
                f"rr_at_{k}": sys_rr_at_k,
                f"ndcg_at_{k}": sys_ndcg_at_k,
            }

        complete = len(split_unjudged) == 0 and len(split_qids) > 0
        systems_summary: dict[str, dict] | None = None
        bootstrap_ci: dict[str, dict] | None = None
        bootstrap_ci_rr: dict[str, dict] | None = None
        bootstrap_ci_ndcg: dict[str, dict] | None = None

        if complete:
            systems_summary = {}
            for sys_name in systems:
                vals = [per_query[qid][f"p_at_{k}"][sys_name] for qid in split_qids]
                systems_summary[sys_name] = {
                    f"mean_p_at_{k}": round(float(np.mean(vals)), 6),
                    "total_relevant_at_k": int(sum(per_query[qid]["relevant_at_k"][sys_name] for qid in split_qids)),
                    f"mean_mrr_at_{k}": round(float(np.mean([per_query[qid][f"rr_at_{k}"][sys_name] for qid in split_qids])), 6),
                    f"mean_ndcg_at_{k}": round(
                        float(np.mean([per_query[qid][f"ndcg_at_{k}"][sys_name] for qid in split_qids])), 6
                    ),
                }
            if "sbert" in systems:
                cis: dict[str, dict[str, dict]] = {}
                for metric in (f"p_at_{k}", f"rr_at_{k}", f"ndcg_at_{k}"):
                    cis[metric] = {}
                    sbert_vals = [per_query[qid][metric]["sbert"] for qid in split_qids]
                    for baseline in ("tfidf_doc", "tfidf_passage"):
                        if baseline in systems:
                            base_vals = [per_query[qid][metric][baseline] for qid in split_qids]
                            cis[metric][f"sbert_minus_{baseline}"] = paired_bootstrap_ci(
                                sbert_vals,
                                base_vals,
                                n_bootstrap=n_bootstrap,
                                seed=seed,
                            )
                bootstrap_ci = cis[f"p_at_{k}"]
                bootstrap_ci_rr = cis[f"rr_at_{k}"]
                bootstrap_ci_ndcg = cis[f"ndcg_at_{k}"]

        splits_out[split_name] = {
            "complete": complete,
            "num_queries": len(split_qids),
            "num_scored": len(scored_qids),
            "unjudged_queries": split_unjudged,
            "systems": systems_summary,
            "paired_bootstrap_95_ci": bootstrap_ci,
            "paired_bootstrap_95_ci_mrr": bootstrap_ci_rr,
            "paired_bootstrap_95_ci_ndcg": bootstrap_ci_ndcg,
            "per_query": per_query,
        }

    return {
        "k": k,
        "systems": runs_payload.get("systems", {}),
        "unjudged": unjudged_all,
        "splits": splits_out,
    }


def _resolve_judgment_file(
    annotations_dir: Path,
    annotator: str | None,
    judgments_path: Path | None,
) -> tuple[Path | None, list[Path]]:
    if judgments_path is not None:
        return (judgments_path if judgments_path.exists() else None), []
    if annotator is not None:
        candidate = annotations_dir / f"relevance_{annotator}.json"
        return (candidate if candidate.exists() else None), []
    if not annotations_dir.exists():
        return None, []
    found = sorted(
        p
        for p in annotations_dir.glob("relevance_*.json")
        if p.is_file() and p.name != "relevance_pool.json"
    )
    if len(found) == 1:
        return found[0], found
    return None, found


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate retrieval runs against human relevance judgments.")
    ap.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    ap.add_argument("--annotations-dir", type=Path, default=ANNOTATIONS)
    ap.add_argument("--annotator", type=str, default=None, help="Annotator name (reads relevance_<annotator>.json)")
    ap.add_argument("--judgments", type=Path, default=None, help="Explicit path to relevance_<annotator>.json")
    ap.add_argument("--out", type=Path, default=DEFAULT_SCORES_OUT)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    if not args.runs.exists():
        print(f"Runs file not found: {args.runs}. Run scripts/build_pool.py first.")
        return 1

    resolved, all_found = _resolve_judgment_file(args.annotations_dir, args.annotator, args.judgments)
    if resolved is None:
        if len(all_found) > 1:
            names = ", ".join(p.name for p in all_found)
            print(f"Multiple judgment files found ({names}). Pass --annotator <name> or --judgments <path>.")
            return 1
        print(
            "No human relevance judgments found yet in "
            f"{args.annotations_dir} (expected relevance_<annotator>.json).\n"
            "Judge the pooled postings by hand first with:\n"
            "  python tools/label_server.py --annotator a1\n"
            "Then re-run scripts/eval_retrieval.py."
        )
        return 0

    with open(args.runs, encoding="utf-8") as f:
        runs_payload = json.load(f)
    with open(resolved, encoding="utf-8") as f:
        judgments = json.load(f)

    result = evaluate_runs(
        runs_payload,
        judgments,
        k=args.k,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    result["judgments_file"] = str(resolved)

    unjudged = result["splits"]["test"]["unjudged_queries"]
    if unjudged:
        total_missing = sum(len(pids) for pids in unjudged.values())
        print(
            f"Refusing to score {len(unjudged)} query(ies) with {total_missing} unjudged top-{args.k} posting(s):"
        )
        for qid, pids in unjudged.items():
            print(f"  {qid}: {', '.join(pids)}")
        print("Complete all top-5 judgments in the labeling UI before running final evaluation.")
        return 1

    _write_json_atomic(args.out, result)
    print(f"Evaluated {resolved.name} and wrote scores to {args.out}\n")

    for split_name in ("test", "dev"):
        sp = result["splits"][split_name]
        if not sp["complete"]:
            continue
        print(f"=== {split_name.upper()} split ({sp['num_queries']} queries) ===")
        for sys_name, stats in (sp["systems"] or {}).items():
            print(
                f"  {sys_name:14s}  P@{args.k} = {stats[f'mean_p_at_{args.k}']:.4f}  "
                f"MRR@{args.k} = {stats[f'mean_mrr_at_{args.k}']:.4f}  "
                f"nDCG@{args.k} = {stats[f'mean_ndcg_at_{args.k}']:.4f}"
            )
        for label, key in (("P", "paired_bootstrap_95_ci"), ("MRR", "paired_bootstrap_95_ci_mrr"), ("nDCG", "paired_bootstrap_95_ci_ndcg")):
            for comp_name, ci in (sp[key] or {}).items():
                print(
                    f"  {label:4s} {comp_name:24s}  diff = {ci['diff']:+.4f}  "
                    f"95% CI = [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]"
                )
        print("  Per-query:")
        for qid, qinfo in sp["per_query"].items():
            scores_str = "  ".join(f"{s}={v:.2f}" for s, v in qinfo[f"p_at_{args.k}"].items())
            print(f"    {qid}: rel_found={qinfo['relevant_found']:2d}  {scores_str}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
