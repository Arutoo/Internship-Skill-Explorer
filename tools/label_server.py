"""Local-only annotation and relevance-judging server (Python stdlib only) + agreement CLI.

Usage:
  python tools/label_server.py --annotator a1 [--port 8765] [--postings id1,id2]
  python tools/label_server.py --agreement a1 a2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Mapping, Sequence
from urllib.parse import parse_qs, urlparse

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from skillexplorer.paths import ANNOTATIONS, DATA, POSTINGS
from skillexplorer.schema import KNOWLEDGE, LABELS, SKILL, Posting, load_postings
from skillexplorer.textprep import posting_tokens

GUIDELINE_VERSION = 2
ANNOTATOR_RE = re.compile(r"^[A-Za-z0-9_-]+$")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
}


def validate_annotator(name: str) -> str:
    if not isinstance(name, str) or not ANNOTATOR_RE.fullmatch(name):
        raise ValueError(
            f"Invalid annotator name {name!r}: must contain only letters, digits, '-' and '_'."
        )
    return name


def text_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def is_local_host_header(host: str | None) -> bool:
    if not host:
        return False
    host = host.strip()
    if not host:
        return False
    parsed = urlparse(f"http://{host}")
    if not parsed.hostname:
        return False
    if parsed.path or parsed.params or parsed.query or parsed.fragment or parsed.username or parsed.password:
        return False
    return parsed.hostname.lower() in LOCAL_HOSTS


def is_local_origin_header(origin: str | None) -> bool:
    if origin is None or origin == "":
        return True
    parsed = urlparse(origin.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    if not parsed.hostname:
        return False
    return parsed.hostname.lower() in LOCAL_HOSTS


def _atomic_write_json(path: Path, payload: object, *, forbid_empty_overwrite: bool = True) -> None:
    if forbid_empty_overwrite and path.exists() and path.stat().st_size > 0:
        if payload == {} or payload == [] or (
            isinstance(payload, dict) and "postings" in payload and not payload["postings"]
        ):
            raise ValueError(f"Refusing to overwrite existing non-empty file {path} with empty data.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + ".", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
        for attempt in range(6):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05 * 2**attempt)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def build_posting_token_index(posting: Posting) -> dict:
    """Precompute sentence token structures and valid token boundaries for fast validation & UI."""
    toks, offs = posting_tokens(posting)
    sentences_payload = []
    start_to_sent: dict[int, tuple[int, int]] = {}
    end_to_sent: dict[int, tuple[int, int]] = {}
    for sent_idx, (s_toks, s_offs) in enumerate(zip(toks, offs)):
        if not s_offs:
            continue
        sent_start = s_offs[0][0]
        sent_end = s_offs[-1][1]
        tok_entries = []
        for tok_idx, (tok_text, (a, b)) in enumerate(zip(s_toks, s_offs)):
            start_to_sent[a] = (sent_idx, tok_idx)
            end_to_sent[b] = (sent_idx, tok_idx)
            tok_entries.append({"index": tok_idx, "start": a, "end": b, "text": tok_text})
        sentences_payload.append(
            {
                "index": sent_idx,
                "start": sent_start,
                "end": sent_end,
                "tokens": tok_entries,
            }
        )
    return {
        "sentences": sentences_payload,
        "start_to_sent": start_to_sent,
        "end_to_sent": end_to_sent,
        "token_offsets": offs,
        "word_count": sum(len(s) for s in toks),
    }


def validate_spans(
    posting: Posting,
    spans: Sequence[Mapping],
    token_index: dict | None = None,
) -> list[dict]:
    """Validate and normalize span dicts for a posting. Raises ValueError on any violation."""
    if not isinstance(spans, list):
        raise ValueError("spans must be a list")
    if token_index is None:
        token_index = build_posting_token_index(posting)
    start_to_sent = token_index["start_to_sent"]
    end_to_sent = token_index["end_to_sent"]
    text_len = len(posting.text)

    normalized: list[dict] = []
    for raw in spans:
        if not isinstance(raw, Mapping):
            raise ValueError("Each span must be an object")
        start = raw.get("start")
        end = raw.get("end")
        label = raw.get("label")
        if isinstance(start, bool) or not isinstance(start, int):
            raise ValueError("Span start must be an integer")
        if isinstance(end, bool) or not isinstance(end, int):
            raise ValueError("Span end must be an integer")
        if label not in LABELS:
            raise ValueError(f"Invalid label {label!r}; expected one of {LABELS}")
        if not (0 <= start < end <= text_len):
            raise ValueError(f"Span ({start}, {end}) out of bounds for text length {text_len}")
        if start not in start_to_sent:
            raise ValueError(f"Span start {start} does not align to a token boundary")
        if end not in end_to_sent:
            raise ValueError(f"Span end {end} does not align to a token boundary")
        s_sent, s_tok = start_to_sent[start]
        e_sent, e_tok = end_to_sent[end]
        if s_sent != e_sent:
            raise ValueError(
                f"Span ({start}, {end}) crosses sentence boundary (sentence {s_sent} to {e_sent})"
            )
        if e_tok < s_tok:
            raise ValueError(f"Span ({start}, {end}) has end before start")
        normalized.append({"start": start, "end": end, "label": label})

    normalized.sort(key=lambda s: (s["start"], s["end"], s["label"]))
    by_label: dict[str, list[dict]] = {SKILL: [], KNOWLEDGE: []}
    for sp in normalized:
        prev_list = by_label[sp["label"]]
        if prev_list and sp["start"] < prev_list[-1]["end"]:
            raise ValueError(
                f"Overlapping {sp['label']} spans are not allowed: "
                f"({prev_list[-1]['start']}, {prev_list[-1]['end']}) and ({sp['start']}, {sp['end']})"
            )
        prev_list.append(sp)
    return normalized


class LabelStore:
    """Thread-safe store for span annotations and relevance judgments with atomic saves and seq ordering."""

    def __init__(
        self,
        *,
        annotator: str,
        annotations_dir: Path,
        postings_path: Path,
        queries_path: Path,
        pool_path: Path | None = None,
        posting_ids_filter: Sequence[str] | None = None,
    ) -> None:
        self.annotator = validate_annotator(annotator)
        self.annotations_dir = Path(annotations_dir)
        self.spans_path = self.annotations_dir / f"spans_{self.annotator}.json"
        self.relevance_path = self.annotations_dir / f"relevance_{self.annotator}.json"
        self.pool_path = Path(pool_path) if pool_path is not None else self._resolve_pool_path()
        self.lock = threading.Lock()

        all_postings = load_postings(postings_path, split=None)
        self.all_postings_by_id: dict[str, Posting] = {p.id: p for p in all_postings}

        if posting_ids_filter:
            missing_ids = [pid for pid in posting_ids_filter if pid not in self.all_postings_by_id]
            if missing_ids:
                raise ValueError(f"Unknown posting IDs requested via --postings: {', '.join(missing_ids)}")
            self.annotate_postings: list[Posting] = [self.all_postings_by_id[pid] for pid in posting_ids_filter]
        else:
            self.annotate_postings = [p for p in all_postings if p.split == "test"]
        self.annotate_by_id: dict[str, Posting] = {p.id: p for p in self.annotate_postings}
        self._token_indexes: dict[str, dict] = {
            p.id: build_posting_token_index(p) for p in self.annotate_postings
        }

        self.queries: list[dict] = []
        if queries_path.exists():
            with open(queries_path, encoding="utf-8") as f:
                self.queries = json.load(f)
        self.pool: dict[str, list[str]] = {}
        self.pool_missing = True
        if self.pool_path.exists():
            with open(self.pool_path, encoding="utf-8") as f:
                self.pool = json.load(f)
            self.pool_missing = False

        self.spans_state = self._load_spans_file()
        self.relevance_state = self._load_relevance_file()
        for pid, entry in self.spans_state["postings"].items():
            posting = self.all_postings_by_id.get(pid)
            if posting is None or entry.get("text_sha1") != text_sha1(posting.text):
                raise ValueError(
                    f"{self.spans_path.name} was made for a different version of posting {pid}. "
                    "Restore the original data/processed/postings.jsonl before labeling."
                )
        self._annotate_seq: dict[tuple[str, str], int] = {}
        self._judge_seq: dict[tuple[str, str, str], int] = {}

    def _resolve_pool_path(self) -> Path:
        local = self.annotations_dir / "relevance_pool.json"
        if local.exists():
            return local
        return ANNOTATIONS / "relevance_pool.json"

    def _load_spans_file(self) -> dict:
        if self.spans_path.exists() and self.spans_path.stat().st_size > 0:
            with open(self.spans_path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or not isinstance(data.get("postings"), dict):
                raise ValueError(f"Malformed spans file: {self.spans_path}")
            data.setdefault("annotator", self.annotator)
            data.setdefault("guideline_version", GUIDELINE_VERSION)
            return data
        return {
            "annotator": self.annotator,
            "guideline_version": GUIDELINE_VERSION,
            "postings": {},
        }

    def _load_relevance_file(self) -> dict[str, dict[str, int]]:
        if self.relevance_path.exists() and self.relevance_path.stat().st_size > 0:
            with open(self.relevance_path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError(f"Malformed relevance file: {self.relevance_path}")
            return data
        return {}

    def annotate_init_payload(self) -> dict:
        with self.lock:
            saved_postings = self.spans_state.get("postings", {})
            items = []
            for p in self.annotate_postings:
                entry = saved_postings.get(p.id, {})
                items.append(
                    {
                        "id": p.id,
                        "title": p.title,
                        "company": p.company,
                        "location": p.location,
                        "category": p.category,
                        "word_count": self._token_indexes[p.id]["word_count"],
                        "done": bool(entry.get("done", False)),
                        "span_count": len(entry.get("spans", [])),
                    }
                )
            return {
                "annotator": self.annotator,
                "guideline_version": GUIDELINE_VERSION,
                "postings": items,
            }

    def annotate_posting_payload(self, posting_id: str) -> dict:
        posting = self.annotate_by_id.get(posting_id)
        if posting is None:
            raise KeyError(f"Posting {posting_id!r} is not in the annotation set")
        idx = self._token_indexes[posting_id]
        with self.lock:
            entry = self.spans_state.get("postings", {}).get(posting_id, {})
            return {
                "id": posting.id,
                "title": posting.title,
                "company": posting.company,
                "location": posting.location,
                "category": posting.category,
                "text": posting.text,
                "text_sha1": text_sha1(posting.text),
                "word_count": idx["word_count"],
                "sentences": idx["sentences"],
                "done": bool(entry.get("done", False)),
                "spans": list(entry.get("spans", [])),
            }

    def save_posting_spans(
        self,
        *,
        posting_id: str,
        done: bool,
        spans: Sequence[Mapping],
        seq: int | None = None,
        client_id: str = "default",
    ) -> dict:
        posting = self.annotate_by_id.get(posting_id)
        if posting is None:
            raise KeyError(f"Posting {posting_id!r} is not in the annotation set")
        if not isinstance(done, bool):
            raise ValueError("done must be a boolean")
        if seq is not None and (isinstance(seq, bool) or not isinstance(seq, int)):
            raise ValueError("seq must be an integer")

        validated = validate_spans(posting, spans, self._token_indexes[posting_id])
        sha = text_sha1(posting.text)

        with self.lock:
            seq_key = (str(client_id), posting_id)
            if seq is not None:
                prev_seq = self._annotate_seq.get(seq_key)
                if prev_seq is not None and seq <= prev_seq:
                    current = self.spans_state["postings"].get(
                        posting_id, {"done": False, "text_sha1": sha, "spans": []}
                    )
                    return {
                        "ok": True,
                        "applied": False,
                        "stale": True,
                        "latest_seq": prev_seq,
                        "posting_id": posting_id,
                        "done": current["done"],
                        "spans": current["spans"],
                        "text_sha1": current["text_sha1"],
                    }
                self._annotate_seq[seq_key] = seq

            self.spans_state = self._load_spans_file()
            self.spans_state["annotator"] = self.annotator
            self.spans_state["guideline_version"] = GUIDELINE_VERSION
            self.spans_state["postings"][posting_id] = {
                "done": done,
                "text_sha1": sha,
                "spans": validated,
            }
            _atomic_write_json(self.spans_path, self.spans_state, forbid_empty_overwrite=True)
            return {
                "ok": True,
                "applied": True,
                "stale": False,
                "posting_id": posting_id,
                "done": done,
                "spans": validated,
                "text_sha1": sha,
            }

    def judge_init_payload(self) -> dict:
        with self.lock:
            q_by_id = {q["id"]: q for q in self.queries}
            ordered_qids = [q["id"] for q in self.queries if q["id"] in self.pool and q.get("split") != "dev"]
            for qid in self.pool:
                if qid not in q_by_id:
                    ordered_qids.append(qid)
            items = [
                {
                    "id": qid,
                    "text": q_by_id[qid]["text"] if qid in q_by_id else qid,
                    "pool": list(self.pool.get(qid, [])),
                }
                for qid in ordered_qids
            ]
            judgments_copy = {qid: dict(vals) for qid, vals in self.relevance_state.items()}
            return {
                "annotator": self.annotator,
                "pool_missing": self.pool_missing,
                "queries": items,
                "judgments": judgments_copy,
            }

    def judge_posting_payload(self, posting_id: str) -> dict:
        posting = self.all_postings_by_id.get(posting_id)
        if posting is None:
            raise KeyError(f"Posting {posting_id!r} not found")
        return {
            "id": posting.id,
            "title": posting.title,
            "company": posting.company,
            "location": posting.location,
            "text": posting.text,
        }

    def save_relevance(
        self,
        *,
        query_id: str,
        posting_id: str,
        relevant: int,
        seq: int | None = None,
        client_id: str = "default",
    ) -> dict:
        if query_id not in self.pool:
            raise KeyError(f"Query {query_id!r} is not in the relevance pool")
        if posting_id not in self.pool[query_id]:
            raise KeyError(f"Posting {posting_id!r} is not in the pool for query {query_id!r}")
        if isinstance(relevant, bool) or relevant not in (0, 1):
            raise ValueError("relevant must be 0 or 1")
        if seq is not None and (isinstance(seq, bool) or not isinstance(seq, int)):
            raise ValueError("seq must be an integer")

        with self.lock:
            seq_key = (str(client_id), query_id, posting_id)
            if seq is not None:
                prev_seq = self._judge_seq.get(seq_key)
                if prev_seq is not None and seq <= prev_seq:
                    cur_val = self.relevance_state.get(query_id, {}).get(posting_id)
                    return {
                        "ok": True,
                        "applied": False,
                        "stale": True,
                        "latest_seq": prev_seq,
                        "query_id": query_id,
                        "posting_id": posting_id,
                        "relevant": cur_val,
                    }
                self._judge_seq[seq_key] = seq

            self.relevance_state = self._load_relevance_file()
            self.relevance_state.setdefault(query_id, {})[posting_id] = int(relevant)
            _atomic_write_json(self.relevance_path, self.relevance_state, forbid_empty_overwrite=True)
            return {
                "ok": True,
                "applied": True,
                "stale": False,
                "query_id": query_id,
                "posting_id": posting_id,
                "relevant": int(relevant),
            }


def _make_handler(store: LabelStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass

        def _check_local_headers(self) -> bool:
            if not is_local_host_header(self.headers.get("Host")):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden Host header (localhost only)."})
                return False
            if not is_local_origin_header(self.headers.get("Origin")):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden Origin header (localhost only)."})
                return False
            return True

        def _send_json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_static_file(self, filename: str) -> None:
            safe_name = Path(filename).name
            if safe_name != filename:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            path = (STATIC_DIR / safe_name).resolve()
            if path.parent != STATIC_DIR.resolve() or not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            ctype = STATIC_CONTENT_TYPES.get(path.suffix, "application/octet-stream")
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict:
            raw_len = self.headers.get("Content-Length")
            if not raw_len:
                raise ValueError("Empty request body")
            length = int(raw_len)
            if length <= 0 or length > 5 * 1024 * 1024:
                raise ValueError("Invalid Content-Length")
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:
            if not self._check_local_headers():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/":
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", "/annotate")
                self.end_headers()
                return
            if path == "/annotate":
                self._send_static_file("annotate.html")
                return
            if path == "/judge":
                self._send_static_file("judge.html")
                return
            if path.startswith("/static/"):
                self._send_static_file(path[len("/static/"):])
                return
            if path == "/api/annotate/init":
                self._send_json(HTTPStatus.OK, store.annotate_init_payload())
                return
            if path == "/api/annotate/posting":
                pid = (qs.get("id") or [""])[0]
                try:
                    self._send_json(HTTPStatus.OK, store.annotate_posting_payload(pid))
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            if path == "/api/judge/init":
                self._send_json(HTTPStatus.OK, store.judge_init_payload())
                return
            if path == "/api/judge/posting":
                pid = (qs.get("id") or [""])[0]
                try:
                    self._send_json(HTTPStatus.OK, store.judge_posting_payload(pid))
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

        def do_POST(self) -> None:
            if not self._check_local_headers():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/annotate/save":
                try:
                    result = store.save_posting_spans(
                        posting_id=str(body.get("posting_id", "")),
                        done=body.get("done", False),
                        spans=body.get("spans", []),
                        seq=body.get("seq"),
                        client_id=str(body.get("client_id", "default")),
                    )
                    self._send_json(HTTPStatus.OK, result)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except OSError as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Could not write the file: {exc}"})
                return

            if path == "/api/judge/save":
                try:
                    result = store.save_relevance(
                        query_id=str(body.get("query_id", "")),
                        posting_id=str(body.get("posting_id", "")),
                        relevant=body.get("relevant"),
                        seq=body.get("seq"),
                        client_id=str(body.get("client_id", "default")),
                    )
                    self._send_json(HTTPStatus.OK, result)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except OSError as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Could not write the file: {exc}"})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

    return Handler


class _Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"


def create_server(
    store: LabelStore,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("Server must bind only to 127.0.0.1")
    return _Server((host, port), _make_handler(store))


def cohens_kappa(y1: Sequence[int], y2: Sequence[int]) -> float:
    """Compute Cohen's kappa between two equal-length sequences of discrete labels."""
    if len(y1) != len(y2):
        raise ValueError("Sequences must have equal length")
    n = len(y1)
    if n == 0:
        return 1.0
    cats = sorted(set(y1) | set(y2))
    agree = sum(1 for a, b in zip(y1, y2) if a == b)
    p_o = agree / n
    p_e = sum((sum(1 for a in y1 if a == c) / n) * (sum(1 for b in y2 if b == c) / n) for c in cats)
    if 1.0 - p_e == 0.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def _token_binary_labels(posting: Posting, spans: Sequence[Mapping], label: str) -> list[int]:
    """Return 1 for each token in posting covered by a span of `label`, else 0."""
    _, offs = posting_tokens(posting)
    label_spans = [(s["start"], s["end"]) for s in spans if s["label"] == label]
    out: list[int] = []
    for sent_offs in offs:
        for a, b in sent_offs:
            covered = any(sa <= a and b <= sb for sa, sb in label_spans)
            out.append(1 if covered else 0)
    return out


def compute_agreement(
    spans_a1: Mapping,
    spans_a2: Mapping,
    postings_by_id: Mapping[str, Posting],
) -> dict:
    """Compute exact-span F1 and token-level Cohen's kappa per label on postings marked done by both."""
    p1 = spans_a1.get("postings", {})
    p2 = spans_a2.get("postings", {})
    shared_done = sorted(
        pid
        for pid in set(p1.keys()) & set(p2.keys())
        if p1[pid].get("done") is True and p2[pid].get("done") is True and pid in postings_by_id
    )

    per_label: dict[str, dict] = {}
    total_tp = 0
    total_n1 = 0
    total_n2 = 0

    for label in LABELS:
        set1: set[tuple[str, int, int]] = set()
        set2: set[tuple[str, int, int]] = set()
        y1: list[int] = []
        y2: list[int] = []

        for pid in shared_done:
            posting = postings_by_id[pid]
            sp1 = p1[pid].get("spans", [])
            sp2 = p2[pid].get("spans", [])
            for s in sp1:
                if s["label"] == label:
                    set1.add((pid, int(s["start"]), int(s["end"])))
            for s in sp2:
                if s["label"] == label:
                    set2.add((pid, int(s["start"]), int(s["end"])))
            y1.extend(_token_binary_labels(posting, sp1, label))
            y2.extend(_token_binary_labels(posting, sp2, label))

        tp = len(set1 & set2)
        n1 = len(set1)
        n2 = len(set2)
        total_tp += tp
        total_n1 += n1
        total_n2 += n2
        f1 = 1.0 if (n1 == 0 and n2 == 0) else (2.0 * tp / (n1 + n2))
        kappa = cohens_kappa(y1, y2) if y1 else 1.0

        per_label[label] = {
            "exact_span_f1": round(f1, 6),
            "token_cohens_kappa": round(kappa, 6),
            "matches": tp,
            "count_a1": n1,
            "count_a2": n2,
            "tokens": len(y1),
        }

    micro_f1 = 1.0 if (total_n1 == 0 and total_n2 == 0) else (2.0 * total_tp / (total_n1 + total_n2))
    return {
        "shared_done_postings": shared_done,
        "num_shared_done": len(shared_done),
        "per_label": per_label,
        "micro_exact_span_f1": round(micro_f1, 6),
    }


def run_agreement_cli(
    annotator1: str,
    annotator2: str,
    *,
    annotations_dir: Path,
    postings_path: Path,
) -> int:
    a1 = validate_annotator(annotator1)
    a2 = validate_annotator(annotator2)
    path1 = annotations_dir / f"spans_{a1}.json"
    path2 = annotations_dir / f"spans_{a2}.json"
    for p in (path1, path2):
        if not p.exists():
            print(f"Annotation file not found: {p}")
            return 1
    with open(path1, encoding="utf-8") as f:
        d1 = json.load(f)
    with open(path2, encoding="utf-8") as f:
        d2 = json.load(f)
    postings_by_id = {p.id: p for p in load_postings(postings_path, split=None)}

    report = compute_agreement(d1, d2, postings_by_id)
    print(f"Inter-annotator agreement: {a1} vs {a2}")
    print(f"Shared done postings: {report['num_shared_done']}")
    if report["num_shared_done"] == 0:
        print("No postings are marked done by both annotators yet.")
        return 0
    print(f"Postings: {', '.join(report['shared_done_postings'])}")
    for label in LABELS:
        s = report["per_label"][label]
        print(
            f"  {label:10s}  exact-span F1 = {s['exact_span_f1']:.4f} "
            f"(matches={s['matches']}, {a1}={s['count_a1']}, {a2}={s['count_a2']})  "
            f"token Cohen's kappa = {s['token_cohens_kappa']:.4f} (n_tokens={s['tokens']})"
        )
    print(f"  {'MICRO':10s}  exact-span F1 = {report['micro_exact_span_f1']:.4f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local skill-span annotation and relevance-judging tool.")
    ap.add_argument("--annotator", type=str, default=None, help="Annotator name (letters, digits, -, _)")
    ap.add_argument("--port", type=int, default=8765, help="Port on 127.0.0.1 (default: 8765)")
    ap.add_argument(
        "--postings",
        type=str,
        default=None,
        help="Optional comma-separated posting IDs for /annotate (e.g. for second annotator)",
    )
    ap.add_argument(
        "--agreement",
        nargs=2,
        metavar=("A1", "A2"),
        default=None,
        help="Compute exact-span F1 and token-level Cohen's kappa between two annotators",
    )
    ap.add_argument("--annotations-dir", type=Path, default=ANNOTATIONS)
    ap.add_argument("--postings-file", type=Path, default=POSTINGS)
    ap.add_argument("--queries-file", type=Path, default=DATA / "queries.json")
    ap.add_argument("--pool-file", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.agreement:
        return run_agreement_cli(
            args.agreement[0],
            args.agreement[1],
            annotations_dir=args.annotations_dir,
            postings_path=args.postings_file,
        )

    if not args.annotator:
        ap.error("Specify --annotator <name> to launch the UI, or --agreement <a1> <a2>.")

    posting_ids_filter = (
        [x.strip() for x in args.postings.split(",") if x.strip()] if args.postings else None
    )
    store = LabelStore(
        annotator=args.annotator,
        annotations_dir=args.annotations_dir,
        postings_path=args.postings_file,
        queries_path=args.queries_file,
        pool_path=args.pool_file,
        posting_ids_filter=posting_ids_filter,
    )
    server = create_server(store, host="127.0.0.1", port=args.port)
    actual_port = server.server_address[1]
    print(f"Labeling server running for annotator '{store.annotator}' (annotations dir: {store.annotations_dir})")
    print(f"  Annotate spans : http://127.0.0.1:{actual_port}/annotate")
    print(f"  Judge relevance: http://127.0.0.1:{actual_port}/judge")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
