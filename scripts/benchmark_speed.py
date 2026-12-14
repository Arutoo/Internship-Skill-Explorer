"""Measure how long indexing, search and skill extraction take, as the app would run them."""
from __future__ import annotations

import json
import platform
import statistics
import time

import torch

from skillexplorer.extractors import available_extractors, load_extractor
from skillexplorer.paths import DATA, POSTINGS, RESULTS
from skillexplorer.retrieval import SbertRetriever, TfidfDocRetriever, TfidfPassageRetriever
from skillexplorer.schema import load_postings
from skillexplorer.textprep import extract_posting

OUT = RESULTS / "speed.json"


def _timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - start


def bench_retrieval(postings, queries) -> dict:
    builders = {
        "tfidf_doc": lambda: TfidfDocRetriever(postings),
        "tfidf_passage": lambda: TfidfPassageRetriever(postings),
        "sbert": lambda: SbertRetriever(postings, device="cpu", cache=False),
    }
    out: dict = {}
    for name, build in builders.items():
        retriever, build_s = _timed(build)
        retriever.search(queries[0], k=5)
        latencies = []
        for q in queries:
            _, sec = _timed(lambda: retriever.search(q, k=5))
            latencies.append(sec * 1000)
        out[name] = {
            "index_build_seconds": round(build_s, 2),
            "query_ms_median": round(statistics.median(latencies), 1),
            "query_ms_max": round(max(latencies), 1),
        }
    return out


def bench_extraction(postings) -> dict:
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    words = sum(len(p.text.split()) for p in postings)
    out: dict = {"postings": len(postings), "words": words}
    for name in available_extractors():
        for device in devices if name != "dictionary" else ["cpu"]:
            if name == "dictionary":
                extractor, load_s = _timed(lambda: load_extractor(name))
            else:
                from skillexplorer.ner import TransformerExtractor
                from skillexplorer.paths import MODELS

                extractor, load_s = _timed(lambda: TransformerExtractor(MODELS / name, device=device, name=name))
            extract_posting(extractor, postings[0])
            _, total = _timed(lambda: [extract_posting(extractor, p) for p in postings])
            out[f"{name}_{device}"] = {
                "load_seconds": round(load_s, 2),
                "total_seconds": round(total, 2),
                "seconds_per_posting": round(total / len(postings), 3),
            }
            del extractor
            if device == "cuda":
                torch.cuda.empty_cache()
    return out


def main() -> int:
    torch.set_grad_enabled(False)
    postings = load_postings(POSTINGS)
    test = [p for p in postings if p.split == "test"]
    queries = [q["text"] for q in json.loads((DATA / "queries.json").read_text(encoding="utf-8")) if q["split"] == "test"]
    result = {
        "hardware": {
            "cpu": platform.processor(),
            "cpu_threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
        },
        "retrieval_over_142_postings": bench_retrieval(postings, queries),
        "extraction_over_test_postings": bench_extraction(test),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
