"""Run all three retrieval systems on all postings, build the blinded judging pool, and save raw runs."""
from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

from skillexplorer.paths import ANNOTATIONS, DATA, POSTINGS, RESULTS
from skillexplorer.retrieval import (
    DEFAULT_SBERT_MODEL,
    RETRIEVER_NAMES,
    Hit,
    load_retriever,
)
from skillexplorer.schema import Posting, load_postings

DEFAULT_QUERIES = DATA / "queries.json"
DEFAULT_POOL = ANNOTATIONS / "relevance_pool.json"
DEFAULT_RUNS = RESULTS / "retrieval_runs.json"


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


def load_queries(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        queries = json.load(f)
    if not isinstance(queries, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return queries


def build_pool_from_runs(
    runs: Sequence[Mapping],
    query_ids: Sequence[str],
    *,
    k: int = 5,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Pool the union of top-k posting IDs per query across systems and shuffle deterministically."""
    by_query: dict[str, set[str]] = {qid: set() for qid in query_ids}
    for run in runs:
        qid = run["query_id"]
        if qid not in by_query:
            by_query[qid] = set()
        for pid in run["ranked_ids"][:k]:
            by_query[qid].add(str(pid))

    pool: dict[str, list[str]] = {}
    for qid in query_ids:
        items = sorted(by_query.get(qid, set()))
        rng = random.Random(f"{seed}:{qid}")
        rng.shuffle(items)
        pool[qid] = items
    return pool


def find_annotator_judgment_files(annotations_dir: Path) -> list[Path]:
    """Return existing relevance_<annotator>.json files, excluding relevance_pool.json."""
    if not annotations_dir.exists():
        return []
    return sorted(
        p
        for p in annotations_dir.glob("relevance_*.json")
        if p.is_file() and p.name != "relevance_pool.json"
    )


def find_unjudged_pairs(
    pool: Mapping[str, Sequence[str]],
    judgments: Mapping[str, Mapping[str, int]],
) -> dict[str, list[str]]:
    """Return {query_id: [posting_id, ...]} for pooled pairs missing a 0/1 judgment."""
    unjudged: dict[str, list[str]] = {}
    for qid, pids in pool.items():
        q_judged = judgments.get(qid, {})
        missing = [pid for pid in pids if pid not in q_judged or q_judged[pid] not in (0, 1)]
        if missing:
            unjudged[qid] = missing
    return unjudged


def run_systems(
    postings: Sequence[Posting],
    queries: Sequence[Mapping],
    *,
    k: int = 5,
    sbert_model: str = DEFAULT_SBERT_MODEL,
    device: str = "cpu",
    cache: bool = True,
    cache_dir: Path | None = None,
    retrievers: Mapping[str, object] | None = None,
) -> dict:
    """Run all three retrieval systems on all queries and return the structured runs payload."""
    systems_meta: dict[str, dict] = {}
    run_records: list[dict] = []

    for sys_name in RETRIEVER_NAMES:
        if retrievers is not None and sys_name in retrievers:
            ret = retrievers[sys_name]
        elif sys_name == "sbert":
            ret = load_retriever(
                sys_name,
                postings,
                model_name=sbert_model,
                device=device,
                cache=cache,
                cache_dir=cache_dir,
            )
        else:
            ret = load_retriever(sys_name, postings)

        model_name = getattr(ret, "model_name", sys_name)
        systems_meta[sys_name] = {"model_name": model_name}

        for q in queries:
            hits: list[Hit] = ret.search(q["text"], k=k)
            run_records.append(
                {
                    "system": sys_name,
                    "model_name": model_name,
                    "query_id": q["id"],
                    "split": q["split"],
                    "query": q["text"],
                    "ranked_ids": [h.posting_id for h in hits],
                    "scores": [round(float(h.score), 6) for h in hits],
                    "hits": [
                        {
                            "posting_id": h.posting_id,
                            "score": round(float(h.score), 6),
                            "start": int(h.start),
                            "end": int(h.end),
                        }
                        for h in hits
                    ],
                }
            )

    return {
        "k": k,
        "num_postings": len(postings),
        "systems": systems_meta,
        "queries": [{"id": q["id"], "split": q["split"], "text": q["text"]} for q in queries],
        "runs": run_records,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build blinded top-5 relevance pool and save raw retrieval runs.")
    ap.add_argument("--postings", type=Path, default=POSTINGS)
    ap.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    ap.add_argument("--pool-out", type=Path, default=DEFAULT_POOL)
    ap.add_argument("--runs-out", type=Path, default=DEFAULT_RUNS)
    ap.add_argument("--annotations-dir", type=Path, default=ANNOTATIONS)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sbert-model", type=str, default=DEFAULT_SBERT_MODEL)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--no-cache", action="store_true", help="Do not read or write embedding cache on disk.")
    args = ap.parse_args(argv)

    postings = load_postings(args.postings, split=None)
    queries = load_queries(args.queries)
    print(f"Loaded {len(postings)} postings and {len(queries)} queries.")

    runs_payload = run_systems(
        postings,
        queries,
        k=args.k,
        sbert_model=args.sbert_model,
        device=args.device,
        cache=not args.no_cache,
    )
    runs_payload["seed"] = args.seed

    query_ids = [q["id"] for q in queries]
    pool = build_pool_from_runs(runs_payload["runs"], query_ids, k=args.k, seed=args.seed)

    _write_json_atomic(args.runs_out, runs_payload)
    _write_json_atomic(args.pool_out, pool)

    total_pairs = sum(len(pids) for pids in pool.values())
    dev_pairs = sum(len(pool[q["id"]]) for q in queries if q["split"] == "dev")
    test_pairs = sum(len(pool[q["id"]]) for q in queries if q["split"] == "test")
    print(f"Wrote runs to {args.runs_out}")
    print(f"Wrote pool to {args.pool_out}: {total_pairs} total pairs ({dev_pairs} dev, {test_pairs} test).")

    annotator_files = find_annotator_judgment_files(args.annotations_dir)
    if not annotator_files:
        print("No relevance_<annotator>.json files found yet (all pooled pairs are unjudged).")
    else:
        for path in annotator_files:
            with open(path, encoding="utf-8") as f:
                judgments = json.load(f)
            unjudged = find_unjudged_pairs(pool, judgments)
            total_unjudged = sum(len(v) for v in unjudged.values())
            print(f"Existing judgment file {path.name}: {total_unjudged} unjudged pooled pairs.")
            for qid, pids in unjudged.items():
                print(f"  {qid}: {', '.join(pids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
