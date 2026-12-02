"""Precompute skill predictions over bundled postings for every available extractor."""
from __future__ import annotations

import argparse
import inspect
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.precomputed import model_fingerprint, predictions_path, save_predictions
from skillexplorer.paths import DATA, MODELS, POSTINGS, PROCESSED
from skillexplorer.schema import load_postings
from skillexplorer.textprep import extract_posting


def _load_extractor_safe(load_fn, name: str, device: str | None):
    if device is not None:
        sig = inspect.signature(load_fn)
        if "device" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            return load_fn(name, device=device)
    return load_fn(name)


def precompute_extractors(
    extractor_names: list[str] | None = None,
    *,
    postings_path: Path = POSTINGS,
    processed_dir: Path = PROCESSED,
    models_dir: Path = MODELS,
    data_dir: Path = DATA,
    device: str = "cpu",
) -> list[Path]:
    """Run available extractors over bundled postings and write predictions_<name>.jsonl."""
    from skillexplorer.extractors import available_extractors, load_extractor

    available = available_extractors()
    if not available:
        raise RuntimeError("No extractors are currently available from skillexplorer.extractors.")

    targets = extractor_names if extractor_names else list(available)
    missing = [name for name in targets if name not in available]
    if missing:
        raise ValueError(f"Requested extractor(s) not available: {missing}. Available: {available}")

    postings = load_postings(postings_path, split=None)
    written: list[Path] = []

    for name in targets:
        t0 = time.perf_counter()
        extractor = _load_extractor_safe(load_extractor, name, device=device)
        stamp = model_fingerprint(name, extractor, models_dir=models_dir, data_dir=data_dir)
        spans_by_posting = {p.id: extract_posting(extractor, p) for p in postings}
        out_path = predictions_path(name, processed_dir=processed_dir)
        save_predictions(out_path, name, stamp, postings, spans_by_posting)
        elapsed = time.perf_counter() - t0
        total_spans = sum(len(v) for v in spans_by_posting.values())
        print(
            f"[{name}] wrote {len(postings)} postings ({total_spans} spans, stamp={stamp}) "
            f"to {out_path} in {elapsed:.2f}s"
        )
        written.append(out_path)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Precompute skill predictions over bundled postings for available extractors."
    )
    parser.add_argument(
        "--extractors",
        nargs="+",
        default=None,
        help="Optional subset of extractor names to run (defaults to all available).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device passed to neural extractors if supported (default: cpu).",
    )
    args = parser.parse_args()
    precompute_extractors(extractor_names=args.extractors, device=args.device)


if __name__ == "__main__":
    main()
