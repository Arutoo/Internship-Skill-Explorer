"""Tests for retrieval models, passage splitting, embedding cache, pool building, and evaluation."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from skillexplorer.retrieval import (
    Hit,
    SbertRetriever,
    TfidfDocRetriever,
    TfidfPassageRetriever,
    build_passages,
    embedding_cache_key,
    load_retriever,
    split_passages,
)
from skillexplorer.schema import Posting
from skillexplorer.textprep import make_posting

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import build_pool  # noqa: E402
import eval_retrieval  # noqa: E402


def _synthetic_postings() -> list[Posting]:
    return [
        make_posting(
            "p_backend",
            "Backend Software Engineer Intern",
            (
                "Join our platform group to build scalable backend APIs in Python and PostgreSQL. "
                "You will design REST endpoints, tune database queries, and monitor service latency."
            ),
            split="dev",
            category="software",
        ),
        make_posting(
            "p_frontend",
            "Frontend Web Developer Intern",
            (
                "Build accessible user interfaces using React, TypeScript, and modern CSS. "
                "Collaborate closely with product designers on responsive web components."
            ),
            split="dev",
            category="software",
        ),
        make_posting(
            "p_vision",
            "Computer Vision Research Intern",
            (
                "Train object detection and image segmentation models with PyTorch and OpenCV. "
                "Evaluate visual quality inspection pipelines on camera streams."
            ),
            split="test",
            category="data",
        ),
        make_posting(
            "p_embedded",
            "Embedded Systems Intern",
            (
                "Write low-level firmware in C and C++ for microcontrollers and RTOS devices. "
                "Debug hardware interfaces with oscilloscopes and logic analyzers."
            ),
            split="test",
            category="software",
        ),
    ]


class _FakeEncoder:
    """Deterministic bag-of-keywords encoder for testing SbertRetriever without network access."""

    VOCAB = ("python", "backend", "sql", "react", "frontend", "vision", "opencv", "firmware", "c++")

    def __init__(self) -> None:
        self.encode_doc_calls = 0
        self.encode_query_calls = 0

    def _vec(self, text: str) -> np.ndarray:
        low = text.lower()
        v = np.array([1.0 if tok in low else 0.0 for tok in self.VOCAB], dtype=np.float32)
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 0 else v

    def encode_document(self, texts, **kwargs):
        self.encode_doc_calls += 1
        return np.stack([self._vec(t) for t in texts], axis=0)

    def encode_query(self, texts, **kwargs):
        self.encode_query_calls += 1
        return np.stack([self._vec(t) for t in texts], axis=0)


def test_passage_offsets_and_one_sentence_overlap():
    s1 = "First sentence has six words here."
    s2 = "Second sentence also has six words."
    s3 = "Third sentence has another six words."
    s4 = "Fourth sentence closes the whole text."
    raw = f"{s1} {s2} {s3} {s4}"
    p = make_posting("p1", "Awesome Title", raw)

    offsets = split_passages(p, max_words=13, overlap_sentences=1)
    assert len(offsets) == 3

    for start, end in offsets:
        assert 0 <= start < end <= len(p.text)

    assert p.text[offsets[0][0]:offsets[0][1]] == f"{s1} {s2}"
    assert p.text[offsets[1][0]:offsets[1][1]] == f"{s2} {s3}"
    assert p.text[offsets[2][0]:offsets[2][1]] == f"{s3} {s4}"

    passages = build_passages([p], max_words=13, overlap_sentences=1)
    assert all(psg.text.startswith("Awesome Title\n") for psg in passages)
    assert passages[0].start == offsets[0][0]
    assert passages[0].end == offsets[0][1]
    assert p.text[passages[0].start:passages[0].end] == f"{s1} {s2}"


def test_passage_splitting_handles_long_sentence_and_empty_text():
    long_sent = " ".join(f"word{i}" for i in range(150)) + "."
    p_long = make_posting("plong", "Title", f"{long_sent} Short tail sentence.")
    offsets = split_passages(p_long, max_words=120, overlap_sentences=1)
    assert len(offsets) == 2
    assert p_long.text[offsets[0][0]:offsets[0][1]] == long_sent
    assert p_long.text[offsets[1][0]:offsets[1][1]] == "Short tail sentence."

    p_empty = Posting(id="pempty", title="Only Title", company="", location="", text="", sentences=[])
    assert split_passages(p_empty) == [(0, 0)]


def test_tfidf_ranking_evidence_and_edge_cases():
    postings = _synthetic_postings()
    filler = " ".join(["general company overview statement"] * 35) + "."
    target_sent = "You will build distributed Kafka event streams and Go microservices."
    postings.append(
        make_posting("p_kafka", "Systems Intern", f"{filler}\n{target_sent}", split="dev")
    )

    for name in ("tfidf_doc", "tfidf_passage"):
        ret = load_retriever(name, postings)
        hits = ret.search("Python backend APIs PostgreSQL", k=5)
        assert len(hits) >= 1
        assert hits[0].posting_id == "p_backend"
        assert isinstance(hits[0], Hit)
        assert len({h.posting_id for h in hits}) == len(hits)

        khits = ret.search("Kafka event streams Go microservices", k=3)
        assert khits[0].posting_id == "p_kafka"
        p_kafka = next(p for p in postings if p.id == "p_kafka")
        evidence = p_kafka.text[khits[0].start:khits[0].end]
        assert "Kafka" in evidence

        assert ret.search("", k=5) == []
        assert ret.search("   ", k=5) == []
        assert ret.search("nonexistentxyzzyterm", k=5) == []
        assert ret.search("Python", k=0) == []

        hits_many = ret.search("Python", k=100)
        assert len(hits_many) <= len(postings)


def test_title_prefix_enables_matching_and_deterministic_ties():
    p1 = make_posting("b_id", "Kubernetes SRE Intern", "Help our engineering organization succeed.")
    p2 = make_posting("a_id", "Kubernetes SRE Intern", "Help our engineering organization succeed.")

    for cls in (TfidfDocRetriever, TfidfPassageRetriever):
        ret = cls([p1, p2])
        hits = ret.search("Kubernetes SRE", k=5)
        assert [h.posting_id for h in hits] == ["a_id", "b_id"]
        assert hits[0].score == pytest.approx(hits[1].score)
        assert p2.text[hits[0].start:hits[0].end] == "Help our engineering organization succeed."


def test_load_retriever_unknown_name_raises():
    with pytest.raises(ValueError):
        load_retriever("unknown_model", _synthetic_postings())


def test_sbert_mock_ranking_and_cache_invalidation(tmp_path: Path):
    postings = _synthetic_postings()
    enc = _FakeEncoder()
    ret1 = SbertRetriever(
        postings,
        model_name="fake-sbert-v1",
        device="cpu",
        cache=True,
        cache_dir=tmp_path,
        model=enc,
    )
    assert enc.encode_doc_calls == 1
    assert ret1.cache_path.exists()

    hits = ret1.search("python backend sql", k=5)
    assert len(hits) == 1
    assert hits[0].posting_id == "p_backend"
    assert ret1.search("", k=5) == []
    assert ret1.search("unrelated nothingness", k=5) == []

    enc2 = _FakeEncoder()
    ret2 = SbertRetriever(
        postings,
        model_name="fake-sbert-v1",
        device="cpu",
        cache=True,
        cache_dir=tmp_path,
        model=enc2,
    )
    assert enc2.encode_doc_calls == 0
    assert ret2.cache_key == ret1.cache_key
    assert ret2.search("react frontend", k=5)[0].posting_id == "p_frontend"

    mutated = list(postings)
    mutated[0] = make_posting(
        "p_backend",
        "Backend Software Engineer Intern",
        "Updated description mentioning Python, SQL, and Go services.",
    )
    enc3 = _FakeEncoder()
    ret3 = SbertRetriever(
        mutated,
        model_name="fake-sbert-v1",
        device="cpu",
        cache=True,
        cache_dir=tmp_path,
        model=enc3,
    )
    assert ret3.cache_key != ret1.cache_key
    assert enc3.encode_doc_calls == 1

    k_a = embedding_cache_key("model-a", ["hello", "world"])
    k_b = embedding_cache_key("model-b", ["hello", "world"])
    k_c = embedding_cache_key("model-a", ["hell", "oworld"])
    assert len({k_a, k_b, k_c}) == 3

    no_cache_dir = tmp_path / "no_cache"
    SbertRetriever(
        postings,
        model_name="fake-sbert-v1",
        device="cpu",
        cache=False,
        cache_dir=no_cache_dir,
        model=_FakeEncoder(),
    )
    assert not no_cache_dir.exists()


def test_sbert_real_model_cpu_search():
    postings = _synthetic_postings()
    try:
        ret = SbertRetriever(postings, device="cpu", cache=False)
        hits = ret.search("I want to build server-side web APIs and work with databases", k=3)
    except Exception as exc:
        pytest.skip(f"Sentence-BERT model unavailable offline/download failed: {exc}")

    assert len(hits) == 3
    assert hits[0].posting_id == "p_backend"
    p_backend = next(p for p in postings if p.id == "p_backend")
    assert 0 <= hits[0].start < hits[0].end <= len(p_backend.text)


def test_pool_logic_hand_computed(tmp_path: Path):
    runs = [
        {"system": "tfidf_doc", "query_id": "q01", "ranked_ids": ["p1", "p2", "p3", "p4", "p5", "p99"]},
        {"system": "tfidf_passage", "query_id": "q01", "ranked_ids": ["p2", "p3", "p6", "p7", "p8"]},
        {"system": "sbert", "query_id": "q01", "ranked_ids": ["p1", "p6", "p9", "p10", "p11"]},
        {"system": "tfidf_doc", "query_id": "q02", "ranked_ids": ["p1", "p2"]},
        {"system": "sbert", "query_id": "q02", "ranked_ids": ["p2", "p3"]},
    ]
    pool1 = build_pool.build_pool_from_runs(runs, ["q01", "q02"], k=5, seed=123)
    pool2 = build_pool.build_pool_from_runs(runs, ["q01", "q02"], k=5, seed=123)

    assert set(pool1["q01"]) == {"p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11"}
    assert len(pool1["q01"]) == 11
    assert set(pool1["q02"]) == {"p1", "p2", "p3"}
    assert pool1 == pool2
    serialized = json.dumps(pool1)
    assert "tfidf_doc" not in serialized and "tfidf_passage" not in serialized and "sbert" not in serialized

    judgments = {"q01": {"p1": 1, "p2": 0}, "q02": {"p1": 1, "p2": 0, "p3": 1}}
    unjudged = build_pool.find_unjudged_pairs(pool1, judgments)
    assert "q02" not in unjudged
    assert set(unjudged["q01"]) == {"p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11"}


def test_eval_retrieval_hand_computed_p_at_5_ci_and_refusal(tmp_path: Path):
    runs_payload = {
        "k": 5,
        "systems": {
            "tfidf_doc": {"model_name": "tfidf_doc"},
            "tfidf_passage": {"model_name": "tfidf_passage"},
            "sbert": {"model_name": "fake-sbert"},
        },
        "queries": [
            {"id": "q01", "split": "dev", "text": "dev query"},
            {"id": "q02", "split": "test", "text": "test query 1"},
            {"id": "q03", "split": "test", "text": "test query 2"},
        ],
        "runs": [
            {"system": "tfidf_doc", "query_id": "q01", "ranked_ids": ["r1", "r2", "r3", "n1", "n2"]},
            {"system": "tfidf_passage", "query_id": "q01", "ranked_ids": ["r1", "r2", "r3", "r4", "n1"]},
            {"system": "sbert", "query_id": "q01", "ranked_ids": ["r1", "r2", "r3", "r4", "r5"]},
            {"system": "tfidf_doc", "query_id": "q02", "ranked_ids": ["r1", "r2", "n1", "n2", "n3"]},
            {"system": "tfidf_passage", "query_id": "q02", "ranked_ids": ["r1", "r2", "r3", "n1", "n2"]},
            {"system": "sbert", "query_id": "q02", "ranked_ids": ["r1", "r2", "r3", "r4", "n1"]},
            {"system": "tfidf_doc", "query_id": "q03", "ranked_ids": ["r1", "n1", "n2", "n3", "n4"]},
            {"system": "tfidf_passage", "query_id": "q03", "ranked_ids": ["r1", "r2", "n1", "n2", "n3"]},
            {"system": "sbert", "query_id": "q03", "ranked_ids": ["r1", "r2", "r3", "n1", "n2"]},
        ],
    }

    judgments = {
        "q01": {"r1": 1, "r2": 1, "r3": 1, "r4": 1, "r5": 1, "n1": 0, "n2": 0},
        "q02": {"r1": 1, "r2": 1, "r3": 1, "r4": 1, "n1": 0, "n2": 0, "n3": 0},
        "q03": {"r1": 1, "r2": 1, "r3": 1, "n1": 0, "n2": 0, "n3": 0, "n4": 0},
    }

    res = eval_retrieval.evaluate_runs(runs_payload, judgments, k=5, n_bootstrap=2000, seed=7)
    assert res["unjudged"] == {}

    test_sp = res["splits"]["test"]
    assert test_sp["complete"] is True
    assert test_sp["systems"]["sbert"]["mean_p_at_5"] == pytest.approx(0.7)
    assert test_sp["systems"]["tfidf_passage"]["mean_p_at_5"] == pytest.approx(0.5)
    assert test_sp["systems"]["tfidf_doc"]["mean_p_at_5"] == pytest.approx(0.3)
    assert test_sp["per_query"]["q02"]["relevant_found"] == 4
    assert test_sp["per_query"]["q03"]["relevant_found"] == 3

    ci_doc = test_sp["paired_bootstrap_95_ci"]["sbert_minus_tfidf_doc"]
    assert ci_doc["diff"] == pytest.approx(0.4)
    assert ci_doc["ci_low"] == pytest.approx(0.4)
    assert ci_doc["ci_high"] == pytest.approx(0.4)

    ci_pas = test_sp["paired_bootstrap_95_ci"]["sbert_minus_tfidf_passage"]
    assert ci_pas["diff"] == pytest.approx(0.2)
    assert ci_pas["ci_low"] == pytest.approx(0.2)
    assert ci_pas["ci_high"] == pytest.approx(0.2)

    assert test_sp["per_query"]["q02"]["rr_at_5"]["tfidf_doc"] == pytest.approx(1.0)
    assert test_sp["systems"]["sbert"]["mean_mrr_at_5"] == pytest.approx(1.0)
    assert test_sp["per_query"]["q03"]["ndcg_at_5"]["sbert"] == pytest.approx(1.0)
    q03_doc_ndcg = 1.0 / (1.0 + 1.0 / math.log2(3) + 1.0 / math.log2(4))
    assert test_sp["per_query"]["q03"]["ndcg_at_5"]["tfidf_doc"] == pytest.approx(q03_doc_ndcg, abs=1e-6)
    assert test_sp["paired_bootstrap_95_ci_mrr"]["sbert_minus_tfidf_doc"]["diff"] == pytest.approx(0.0)
    assert set(test_sp["paired_bootstrap_95_ci_ndcg"]) == {"sbert_minus_tfidf_doc", "sbert_minus_tfidf_passage"}

    assert eval_retrieval.reciprocal_rank_at_k(["n1", "n2", "r1"], {"n1": 0, "n2": 0, "r1": 1}, k=5) == pytest.approx(1 / 3)
    assert eval_retrieval.reciprocal_rank_at_k(["n1", "n2"], {"n1": 0, "n2": 0}, k=5) == 0.0
    assert eval_retrieval.ndcg_at_k(["n1"], {"n1": 0}, k=5) == 0.0

    dev_sp = res["splits"]["dev"]
    assert dev_sp["complete"] is True
    assert dev_sp["systems"]["sbert"]["mean_p_at_5"] == pytest.approx(1.0)
    assert dev_sp["systems"]["tfidf_doc"]["mean_p_at_5"] == pytest.approx(0.6)
    assert dev_sp["per_query"]["q01"]["relevant_found"] == 5

    partial_judgments = {
        "q01": dict(judgments["q01"]),
        "q02": dict(judgments["q02"]),
        "q03": {k: v for k, v in judgments["q03"].items() if k != "r3"},
    }
    res_partial = eval_retrieval.evaluate_runs(runs_payload, partial_judgments, k=5)
    assert res_partial["unjudged"] == {"q03": ["r3"]}
    assert res_partial["splits"]["test"]["complete"] is False
    assert "q03" not in res_partial["splits"]["test"]["per_query"]
    assert res_partial["splits"]["test"]["systems"] is None

    runs_path = tmp_path / "runs.json"
    runs_path.write_text(json.dumps(runs_payload), encoding="utf-8")
    rc = eval_retrieval.main(
        [
            "--runs",
            str(runs_path),
            "--annotations-dir",
            str(tmp_path / "empty_ann"),
            "--out",
            str(tmp_path / "scores.json"),
        ]
    )
    assert rc == 0
    assert not (tmp_path / "scores.json").exists()
