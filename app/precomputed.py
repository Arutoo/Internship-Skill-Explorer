"""Helpers for precomputed extraction caches with text hashes and model stamps."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from skillexplorer.paths import DATA, MODELS, PROCESSED
from skillexplorer.schema import CharSpan, Extractor, Posting
from skillexplorer.textprep import extract_posting

_MAX_CONTENT_HASH_BYTES = 2 * 1024 * 1024
_SAMPLE_BYTES = 256 * 1024


def text_sha1(text: str) -> str:
    """Return the UTF-8 SHA-1 hex digest of a posting's cleaned text."""
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()


def predictions_path(extractor_name: str, processed_dir: Path = PROCESSED) -> Path:
    """Path to data/processed/predictions_<extractor>.jsonl."""
    return processed_dir / f"predictions_{extractor_name}.jsonl"


def _hash_path_into(hasher: "hashlib._Hash", path: Path, root: Path) -> None:
    """Hash name, size and content. No timestamps, so a copied project keeps its cache valid.

    Large weight files are sampled at the start, middle and end; retraining changes all of them.
    """
    size = path.stat().st_size
    hasher.update(f"{path.relative_to(root).as_posix()}:{size}:".encode("utf-8"))
    with open(path, "rb") as f:
        if size <= _MAX_CONTENT_HASH_BYTES:
            hasher.update(f.read())
        else:
            for pos in (0, size // 2, size - _SAMPLE_BYTES):
                f.seek(pos)
                hasher.update(f.read(_SAMPLE_BYTES))


def _resolve_model_dir(extractor_name: str, extractor: object | None, models_dir: Path) -> Path | None:
    if extractor is not None:
        for attr in ("model_dir", "checkpoint_dir", "path"):
            val = getattr(extractor, attr, None)
            if val is not None:
                p = Path(val)
                if p.exists():
                    return p
    for candidate in (
        models_dir / extractor_name,
        models_dir / f"{extractor_name}_ner",
        models_dir / f"{extractor_name}-ner",
    ):
        if candidate.exists():
            return candidate
    return None


def model_fingerprint(
    extractor_name: str,
    extractor: object | None = None,
    *,
    models_dir: Path = MODELS,
    data_dir: Path = DATA,
) -> str:
    """Compute a deterministic fingerprint of an extractor's backing files.

    Ensures precomputed predictions from an older dictionary or trained model are
    not silently reused after the underlying files change.
    """
    h = hashlib.sha256()
    h.update(f"extractor:{extractor_name}\0".encode("utf-8"))

    if extractor_name == "dictionary":
        skills_csv = data_dir / "dictionary" / "skills.csv"
        dict_py = Path(__file__).resolve().parents[1] / "src" / "skillexplorer" / "dictionary.py"
        found = False
        if skills_csv.exists():
            _hash_path_into(h, skills_csv, data_dir)
            found = True
        if dict_py.exists():
            _hash_path_into(h, dict_py, dict_py.parent)
            found = True
        return f"sha256:{h.hexdigest()[:24]}" if found else ""

    model_dir = _resolve_model_dir(extractor_name, extractor, models_dir)
    if model_dir is None:
        return ""

    if model_dir.is_file():
        _hash_path_into(h, model_dir, model_dir.parent)
        return f"sha256:{h.hexdigest()[:24]}"

    files = sorted(p for p in model_dir.rglob("*") if p.is_file())
    if not files:
        return ""
    for fpath in files:
        _hash_path_into(h, fpath, model_dir)
    return f"sha256:{h.hexdigest()[:24]}"


def save_predictions(
    path: Path,
    extractor_name: str,
    model_stamp: str,
    postings: Sequence[Posting],
    spans_by_posting: Mapping[str, Sequence[CharSpan]],
) -> None:
    """Atomically write predictions_<extractor>.jsonl with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + ".", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for p in postings:
                spans = spans_by_posting.get(p.id, ())
                record = {
                    "posting_id": p.id,
                    "text_sha1": text_sha1(p.text),
                    "extractor": extractor_name,
                    "model_stamp": model_stamp,
                    "spans": [
                        {
                            "start": sp.start,
                            "end": sp.end,
                            "label": sp.label,
                            "text": sp.text or p.text[sp.start:sp.end],
                        }
                        for sp in spans
                    ],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_valid_predictions(
    path: Path,
    extractor_name: str,
    expected_model_stamp: str,
    postings: Sequence[Posting],
) -> dict[str, list[CharSpan]]:
    """Load precomputed spans whose posting_id, text_sha1, and model_stamp all match."""
    if not expected_model_stamp or not path.exists():
        return {}

    by_id: dict[str, dict] = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                pid = str(rec.get("posting_id", ""))
                if pid:
                    by_id[pid] = rec
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}

    valid: dict[str, list[CharSpan]] = {}
    for p in postings:
        rec = by_id.get(p.id)
        if not rec:
            continue
        if rec.get("extractor", extractor_name) != extractor_name:
            continue
        if rec.get("model_stamp") != expected_model_stamp:
            continue
        if rec.get("text_sha1") != text_sha1(p.text):
            continue
        raw_spans = rec.get("spans")
        if not isinstance(raw_spans, list):
            continue
        spans: list[CharSpan] = []
        ok = True
        for s in raw_spans:
            try:
                start = int(s["start"])
                end = int(s["end"])
                label = str(s["label"])
                txt = str(s.get("text") or p.text[start:end])
                if 0 <= start <= end <= len(p.text):
                    spans.append(CharSpan(start=start, end=end, label=label, text=txt))
                else:
                    ok = False
                    break
            except (KeyError, TypeError, ValueError):
                ok = False
                break
        if ok:
            valid[p.id] = sorted(spans)
    return valid


def resolve_predictions(
    postings: Sequence[Posting],
    extractor_name: str,
    extractor: Extractor,
    *,
    use_precomputed: bool = True,
    processed_dir: Path = PROCESSED,
    models_dir: Path = MODELS,
    data_dir: Path = DATA,
) -> tuple[dict[str, list[CharSpan]], int, int]:
    """Return (spans_by_posting, cached_count, live_count), computing live on any mismatch."""
    spans_by_posting: dict[str, list[CharSpan]] = {}
    cached_count = 0
    live_count = 0

    if use_precomputed:
        stamp = model_fingerprint(
            extractor_name,
            extractor,
            models_dir=models_dir,
            data_dir=data_dir,
        )
        pred_file = predictions_path(extractor_name, processed_dir=processed_dir)
        cached = load_valid_predictions(pred_file, extractor_name, stamp, postings)
        spans_by_posting.update(cached)
        cached_count = len(cached)

    for p in postings:
        if p.id not in spans_by_posting:
            spans_by_posting[p.id] = extract_posting(extractor, p)
            live_count += 1

    return spans_by_posting, cached_count, live_count
