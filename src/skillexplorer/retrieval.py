"""Passage-based and document-based internship retrieval (TF-IDF and Sentence-BERT)."""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .paths import PROCESSED
from .schema import Posting
from .textprep import split_sentences

DEFAULT_MAX_WORDS = 120
DEFAULT_OVERLAP_SENTENCES = 1
DEFAULT_SBERT_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
DEFAULT_EMBEDDINGS_DIR = PROCESSED / "embeddings"
RETRIEVER_NAMES = ("tfidf_doc", "tfidf_passage", "sbert")

_TFIDF_TOKEN_PATTERN = r"(?u)(?:\.net\b|[a-z0-9]+(?:\+\+|#)|[a-z0-9]+)"

_MODEL_CACHE: dict[tuple[str, str], object] = {}


@dataclass(frozen=True)
class Hit:
    posting_id: str
    score: float
    start: int
    end: int


@dataclass(frozen=True)
class Passage:
    posting_id: str
    start: int
    end: int
    text: str


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5) -> list[Hit]:
        ...


def _prefix_title(title: str, body: str) -> str:
    t = (title or "").strip()
    if t and body:
        return f"{t}\n{body}"
    return t or body


def split_passages(
    posting: Posting,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
) -> list[tuple[int, int]]:
    """Split a posting into passages of consecutive sentences up to ~max_words with sentence overlap.

    Returns (start, end) char offsets into posting.text.
    """
    text = posting.text or ""
    sents = list(posting.sentences)
    if not sents:
        if text.strip():
            sents = split_sentences(text) or [(0, len(text))]
        else:
            return [(0, 0)]

    n = len(sents)
    word_counts = [len(text[s:e].split()) for s, e in sents]
    overlap = max(0, overlap_sentences)
    passages: list[tuple[int, int]] = []

    i = 0
    while i < n:
        j = i
        words = 0
        while j < n:
            w = word_counts[j]
            if j > i and words + w > max_words:
                break
            words += w
            j += 1
        passages.append((sents[i][0], sents[j - 1][1]))
        if j >= n:
            break
        i = max(i + 1, j - overlap)
    return passages


def build_passages(
    postings: Sequence[Posting],
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
) -> list[Passage]:
    """Build title-prefixed passages for all postings; offsets refer strictly to Posting.text."""
    out: list[Passage] = []
    for p in postings:
        for start, end in split_passages(p, max_words=max_words, overlap_sentences=overlap_sentences):
            body = p.text[start:end]
            out.append(Passage(posting_id=p.id, start=start, end=end, text=_prefix_title(p.title, body)))
    return out


def _make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=_TFIDF_TOKEN_PATTERN,
        ngram_range=(1, 2),
        sublinear_tf=True,
        norm="l2",
    )


def _fit_tfidf(texts: Sequence[str]):
    if not texts:
        return None, None
    vec = _make_vectorizer()
    try:
        matrix = vec.fit_transform(texts)
    except ValueError:
        return None, None
    return vec, matrix


def _rank_from_passage_scores(
    passages: Sequence[Passage],
    scores: np.ndarray,
    k: int,
    *,
    min_score: float = 0.0,
) -> list[Hit]:
    """Pick each posting's highest-scoring passage and return top-k deterministically."""
    if k <= 0 or len(passages) == 0:
        return []
    best: dict[str, Hit] = {}
    for passage, raw_score in zip(passages, scores):
        score = float(raw_score)
        if not np.isfinite(score) or score <= min_score:
            continue
        prev = best.get(passage.posting_id)
        if prev is None or score > prev.score:
            best[passage.posting_id] = Hit(
                posting_id=passage.posting_id,
                score=score,
                start=passage.start,
                end=passage.end,
            )
    ranked = sorted(best.values(), key=lambda h: (-h.score, h.posting_id, h.start, h.end))
    return ranked[:k]


class TfidfDocRetriever:
    """Whole-document TF-IDF ranker that returns each posting's best TF-IDF passage as evidence."""

    name = "tfidf_doc"

    def __init__(
        self,
        postings: Sequence[Posting],
        *,
        max_words: int = DEFAULT_MAX_WORDS,
        overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
    ) -> None:
        self._postings = list(postings)
        doc_texts = [_prefix_title(p.title, p.text) for p in self._postings]
        self._doc_vec, self._doc_matrix = _fit_tfidf(doc_texts)

        self._passages = build_passages(
            self._postings, max_words=max_words, overlap_sentences=overlap_sentences
        )
        self._passage_vec, self._passage_matrix = _fit_tfidf([p.text for p in self._passages])
        self._posting_passages: dict[str, list[int]] = {}
        for idx, passage in enumerate(self._passages):
            self._posting_passages.setdefault(passage.posting_id, []).append(idx)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if k <= 0 or not query or not query.strip() or self._doc_matrix is None:
            return []
        q_doc = self._doc_vec.transform([query])
        doc_scores = (self._doc_matrix @ q_doc.T).toarray().ravel()

        best_doc: dict[str, float] = {}
        for posting, raw_score in zip(self._postings, doc_scores):
            score = float(raw_score)
            if not np.isfinite(score) or score <= 0.0:
                continue
            prev = best_doc.get(posting.id)
            if prev is None or score > prev:
                best_doc[posting.id] = score

        if not best_doc:
            return []

        top_docs = sorted(best_doc.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        q_pass = self._passage_vec.transform([query]) if self._passage_vec is not None else None

        hits: list[Hit] = []
        for posting_id, doc_score in top_docs:
            p_indices = self._posting_passages.get(posting_id, [])
            if not p_indices:
                hits.append(Hit(posting_id=posting_id, score=doc_score, start=0, end=0))
                continue
            best_idx = p_indices[0]
            if q_pass is not None and self._passage_matrix is not None and len(p_indices) > 1:
                sub_scores = (self._passage_matrix[p_indices] @ q_pass.T).toarray().ravel()
                best_pos = 0
                best_val = float(sub_scores[0])
                for pos in range(1, len(sub_scores)):
                    val = float(sub_scores[pos])
                    if val > best_val:
                        best_val = val
                        best_pos = pos
                best_idx = p_indices[best_pos]
            chosen = self._passages[best_idx]
            hits.append(Hit(posting_id=posting_id, score=doc_score, start=chosen.start, end=chosen.end))
        return hits


class TfidfPassageRetriever:
    """Passage-level TF-IDF retriever; ranks each posting by its highest-scoring passage."""

    name = "tfidf_passage"

    def __init__(
        self,
        postings: Sequence[Posting],
        *,
        max_words: int = DEFAULT_MAX_WORDS,
        overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
    ) -> None:
        self._passages = build_passages(
            postings, max_words=max_words, overlap_sentences=overlap_sentences
        )
        self._vec, self._matrix = _fit_tfidf([p.text for p in self._passages])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if k <= 0 or not query or not query.strip() or self._matrix is None:
            return []
        q_vec = self._vec.transform([query])
        scores = (self._matrix @ q_vec.T).toarray().ravel()
        return _rank_from_passage_scores(self._passages, scores, k=k, min_score=0.0)


def embedding_cache_key(model_name: str, passage_texts: Sequence[str]) -> str:
    """Deterministic SHA-256 key over model name and exact ordered passage texts."""
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(b"\0")
    h.update(str(len(passage_texts)).encode("utf-8"))
    h.update(b"\0")
    for text in passage_texts:
        raw = text.encode("utf-8")
        h.update(str(len(raw)).encode("ascii"))
        h.update(b":")
        h.update(raw)
        h.update(b"\0")
    return h.hexdigest()[:32]


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0.0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 0.0)


def _load_sbert_model(model_name: str, device: str):
    key = (model_name, device)
    model = _MODEL_CACHE.get(key)
    if model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device=device)
        _MODEL_CACHE[key] = model
    return model


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + ".", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, arr)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class SbertRetriever:
    """Dense passage retriever using Sentence-BERT (CPU by default, optional disk embedding cache)."""

    name = "sbert"

    def __init__(
        self,
        postings: Sequence[Posting],
        *,
        model_name: str = DEFAULT_SBERT_MODEL,
        device: str = "cpu",
        cache: bool = True,
        cache_dir: Path | None = None,
        batch_size: int = 64,
        max_words: int = DEFAULT_MAX_WORDS,
        overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
        model: object | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.cache = cache
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_EMBEDDINGS_DIR
        self.batch_size = batch_size
        self._model = model

        self._passages = build_passages(
            postings, max_words=max_words, overlap_sentences=overlap_sentences
        )
        texts = [p.text for p in self._passages]
        self.cache_key = embedding_cache_key(self.model_name, texts)
        self.cache_path = self.cache_dir / f"{self.cache_key}.npy"
        self._embeddings = self._load_or_encode_passages(texts)

    def _get_model(self):
        if self._model is None:
            self._model = _load_sbert_model(self.model_name, self.device)
        return self._model

    def _encode_passages(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        encode_fn = getattr(model, "encode_document", None) or getattr(model, "encode")
        try:
            emb = encode_fn(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except TypeError:
            emb = encode_fn(texts)
        return _l2_normalize(np.asarray(emb, dtype=np.float32))

    def _encode_query(self, query: str) -> np.ndarray:
        model = self._get_model()
        encode_fn = getattr(model, "encode_query", None) or getattr(model, "encode")
        try:
            emb = encode_fn(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except TypeError:
            emb = encode_fn([query])
        arr = np.asarray(emb, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[0]
        return _l2_normalize(arr)

    def _load_or_encode_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if self.cache and self.cache_path.exists():
            try:
                loaded = np.load(self.cache_path, allow_pickle=False)
                if loaded.ndim == 2 and loaded.shape[0] == len(texts):
                    return np.asarray(loaded, dtype=np.float32)
            except (OSError, ValueError):
                pass
        emb = self._encode_passages(texts)
        if self.cache:
            _save_npy_atomic(self.cache_path, emb)
        return emb

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if k <= 0 or not query or not query.strip() or len(self._passages) == 0:
            return []
        q_vec = self._encode_query(query)
        if q_vec.ndim != 1 or q_vec.shape[0] != self._embeddings.shape[1]:
            return []
        scores = self._embeddings @ q_vec
        return _rank_from_passage_scores(self._passages, scores, k=k, min_score=0.0)


def load_retriever(name: str, postings: Sequence[Posting], **kwargs) -> Retriever:
    """Load one of the named retrievers: tfidf_doc, tfidf_passage, sbert."""
    if name == "tfidf_doc":
        return TfidfDocRetriever(postings, **kwargs)
    if name == "tfidf_passage":
        return TfidfPassageRetriever(postings, **kwargs)
    if name == "sbert":
        return SbertRetriever(postings, **kwargs)
    raise ValueError(f"Unknown retriever {name!r}; expected one of {RETRIEVER_NAMES}")
