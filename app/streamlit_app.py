"""Internship Skill Explorer — Streamlit demo application."""
from __future__ import annotations

import hashlib
import html
import inspect
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from app.precomputed import (
    load_valid_predictions,
    model_fingerprint,
    predictions_path,
    text_sha1,
)
from skillexplorer.aggregate import SkillFrequency, skill_frequencies, skill_gap
from skillexplorer.highlight import render_posting_html
from skillexplorer.ingest import IngestResult, is_safe_http_url, read_uploaded_csv
from skillexplorer.normalize import known_canonicals
from skillexplorer.paths import DATA, MODELS, POSTINGS, PROCESSED
from skillexplorer.schema import KNOWLEDGE, SKILL, CharSpan, Posting, load_postings
from skillexplorer.textprep import extract_posting

EXTRACTOR_PRIORITY = ("jobbert", "bert", "dictionary")
EXTRACTOR_LABELS = {
    "jobbert": "JobBERT",
    "bert": "BERT",
    "dictionary": "Dictionary baseline",
}
RETRIEVER_OPTIONS = ("sbert", "tfidf_passage", "tfidf_doc")
RETRIEVER_LABELS = {
    "sbert": "Sentence-BERT",
    "tfidf_passage": "TF-IDF (passages)",
    "tfidf_doc": "TF-IDF (whole posting)",
}
BUNDLED_ATTRIBUTION = (
    "2023–2024 LinkedIn snapshot from Kaggle "
    "(arshkon/linkedin-job-postings, CC BY-SA 4.0). "
    "Original listing links may have expired."
)


def _plain(text: str) -> str:
    """Escape Markdown so posting text shows literally ("$20 to $30" is not a formula)."""
    escaped = re.sub(r"([\\`*_{}\[\]<>()#+\-.!|$~:])", r"\\\1", text or "")
    return escaped.replace("\n", "  \n")


def _ordered_extractors(names: list[str]) -> list[str]:
    priority_index = {name: idx for idx, name in enumerate(EXTRACTOR_PRIORITY)}
    return sorted(names, key=lambda n: (priority_index.get(n, len(EXTRACTOR_PRIORITY)), n))


def _discover_extractors() -> tuple[list[str], str | None]:
    try:
        from skillexplorer import extractors as ext_mod
    except ImportError:
        return [], (
            "The extraction module (`skillexplorer.extractors`) is not available yet. "
            "Extraction features will activate once it is installed."
        )
    try:
        avail = list(ext_mod.available_extractors())
    except Exception as exc:
        return [], f"Could not inspect available extractors: {exc}"
    if not avail:
        return [], (
            "No skill extractors are currently available. "
            "Ensure `data/dictionary/skills.csv` exists or train a NER model under `models/`."
        )
    return _ordered_extractors(avail), None


def _call_load_extractor(name: str):
    from skillexplorer import extractors as ext_mod

    load_fn = ext_mod.load_extractor
    sig = inspect.signature(load_fn)
    if "device" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return load_fn(name, device="cpu")
    return load_fn(name)


def _call_load_retriever(name: str, postings: list[Posting], *, allow_disk_cache: bool):
    from skillexplorer import retrieval as ret_mod

    load_fn = ret_mod.load_retriever
    if name == "sbert":
        sig = inspect.signature(load_fn)
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        kwargs: dict[str, object] = {}
        if accepts_kwargs or "cache" in sig.parameters:
            kwargs["cache"] = allow_disk_cache
        if accepts_kwargs or "device" in sig.parameters:
            kwargs["device"] = "cpu"
        return load_fn(name, postings, **kwargs)
    return load_fn(name, postings)


@st.cache_data(show_spinner=False)
def _load_bundled_postings(path_str: str, mtime_ns: int) -> list[Posting]:
    del mtime_ns
    return load_postings(Path(path_str), split=None)


@st.cache_resource(show_spinner="Loading skill extractor...")
def _get_extractor(extractor_name: str):
    return _call_load_extractor(extractor_name)


@st.cache_resource(show_spinner="Building search index for bundled postings...")
def _get_bundled_retriever(retriever_name: str, postings_sig: str, _postings: list[Posting]):
    del postings_sig
    return _call_load_retriever(retriever_name, _postings, allow_disk_cache=True)


def _postings_signature(postings: list[Posting]) -> str:
    h = hashlib.sha1()
    for p in postings:
        h.update(p.id.encode("utf-8"))
        h.update(b":")
        h.update(text_sha1(p.text).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()[:20]


@st.cache_data(show_spinner="Extracting skills from bundled postings...")
def _get_bundled_predictions(
    extractor_name: str,
    stamp: str,
    postings_sig: str,
    _postings: list[Posting],
) -> tuple[dict[str, list[CharSpan]], int, int]:
    del postings_sig
    pred_file = predictions_path(extractor_name, processed_dir=PROCESSED)
    cached = load_valid_predictions(pred_file, extractor_name, stamp, _postings)
    if len(cached) == len(_postings):
        return cached, len(cached), 0

    extractor = _get_extractor(extractor_name)
    if not stamp:
        stamp2 = model_fingerprint(extractor_name, extractor, models_dir=MODELS, data_dir=DATA)
        if stamp2:
            cached = load_valid_predictions(pred_file, extractor_name, stamp2, _postings)

    spans_by_posting: dict[str, list[CharSpan]] = dict(cached)
    live_count = 0
    for p in _postings:
        if p.id not in spans_by_posting:
            spans_by_posting[p.id] = extract_posting(extractor, p)
            live_count += 1
    return spans_by_posting, len(cached), live_count


def _get_user_predictions(
    upload_key: str,
    extractor_name: str,
    postings: list[Posting],
) -> dict[str, list[CharSpan]]:
    """Compute predictions for user uploads strictly in memory (never written to disk)."""
    cache_bucket: dict[tuple[str, str], dict[str, list[CharSpan]]] = st.session_state.setdefault(
        "_user_predictions", {}
    )
    key = (upload_key, extractor_name)
    if key not in cache_bucket:
        extractor = _get_extractor(extractor_name)
        cache_bucket.clear()
        cache_bucket[key] = {p.id: extract_posting(extractor, p) for p in postings}
    return cache_bucket[key]


def _get_user_retriever(
    upload_key: str,
    retriever_name: str,
    postings: list[Posting],
):
    """Build retriever for user uploads strictly in memory (SbertRetriever cache disabled)."""
    cache_bucket: dict[tuple[str, str], object] = st.session_state.setdefault(
        "_user_retrievers", {}
    )
    key = (upload_key, retriever_name)
    if key not in cache_bucket:
        cache_bucket.clear()
        cache_bucket[key] = _call_load_retriever(
            retriever_name, postings, allow_disk_cache=False
        )
    return cache_bucket[key]


APP_CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Outfit:wght@400..700&display=swap");

:root {
  --p-bg: #f7f3ec;
  --p-surface: #efe8dc;
  --p-surface-2: #e5dccc;
  --p-ink: #2a2622;
  --p-ink-soft: #3d3731;
  --p-muted: #665e55;
  --p-line: rgba(42, 38, 34, 0.13);
  --p-line-strong: rgba(42, 38, 34, 0.26);
  --p-accent: #7a4a2c;
  --p-accent-ink: #ffffff;
  --p-accent-soft: rgba(122, 74, 44, 0.12);
  --font-display: "Outfit", system-ui, sans-serif;
  --r-sm: 8px;
  --r-md: 12px;
  --r-lg: 20px;
  --ease: cubic-bezier(.2, .8, .2, 1);
  --ease-enter: cubic-bezier(.22, 1, .36, 1);
  --m-in: 150ms;
  --m-out: 120ms;
  --m-press: 90ms;
}

header[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1200px;
  padding-top: 64px;
  padding-bottom: 96px;
}

[data-testid="stSidebar"] { border-right: 1px solid var(--p-line); }
[data-testid="stSidebarHeader"] {
  position: absolute;
  top: 0;
  right: 0;
  width: auto;
  height: 64px;
  padding: 0 8px;
  z-index: 2;
}
[data-testid="stSidebarHeader"] [data-testid="stLogoSpacer"] { display: none; }
[data-testid="stSidebarUserContent"] { padding-top: 20px; }
.ise-brand {
  display: flex;
  align-items: center;
  gap: 8px;
  font-family: var(--font-display);
  font-size: 17px;
  font-weight: 500;
  letter-spacing: -0.02em;
  color: var(--p-ink);
  min-height: 24px;
  white-space: nowrap;
  padding-right: 24px;
  margin: 0 0 28px 0;
}
.ise-mark {
  width: 22px;
  height: 22px;
  flex-shrink: 0;
  background: var(--p-accent);
  -webkit-mask: var(--mark) center / contain no-repeat;
  mask: var(--mark) center / contain no-repeat;
  --mark: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Crect x='2' y='2.5' width='20' height='5.5' rx='2.75'/%3E%3Crect x='2' y='9.25' width='14' height='5.5' rx='2.75'/%3E%3Crect x='2' y='16' width='8' height='5.5' rx='2.75'/%3E%3C/svg%3E");
}
.ise-side-label {
  font-size: 13px;
  font-weight: 500;
  color: var(--p-muted);
  margin: 8px 0 4px 0;
}

.ise-hero { margin: 0 0 40px 0; }
.ise-hero h1 {
  font-family: var(--font-display);
  font-size: clamp(34px, 2.6vw + 14px, 52px);
  font-weight: 400;
  letter-spacing: -0.035em;
  line-height: 1.06;
  max-width: 17ch;
  margin: 0 0 20px 0;
  padding: 0;
  color: var(--p-ink);
}
.ise-hero p {
  font-size: 18px;
  line-height: 1.55;
  color: var(--p-ink-soft);
  max-width: 56ch;
  margin: 0;
}
@media (prefers-reduced-motion: no-preference) {
  .ise-hero h1 { animation: ise-rise 700ms var(--ease-enter) both; }
  .ise-hero p { animation: ise-rise 520ms var(--ease-enter) 140ms both; }
}
@keyframes ise-rise {
  from { opacity: 0; transform: translateY(14px); }
  to { opacity: 1; transform: none; }
}

[data-testid="stTabs"] [role="tablist"] {
  gap: 4px;
  padding: 4px;
  width: fit-content;
  max-width: 100%;
  background: var(--p-surface);
  border: 1px solid var(--p-line);
  border-radius: 999px;
  margin-bottom: 32px;
  box-shadow: none;
}
[data-testid="stTabs"] [role="tablist"]::after,
[data-testid="stTabs"] [role="tablist"]::before { display: none; }
[data-testid="stTabs"] .react-aria-SelectionIndicator { display: none; }
[data-testid="stTab"] {
  height: 38px;
  padding: 0 18px;
  margin: 0;
  border-radius: 999px;
  border: none;
  color: var(--p-muted);
  transition: background-color var(--m-in) var(--ease), color var(--m-in) var(--ease);
}
[data-testid="stTab"] p { font-size: 15px; font-weight: 500; color: inherit; }
[data-testid="stTab"]:hover { color: var(--p-ink); }
[data-testid="stTab"][aria-selected="true"] {
  background: var(--p-ink);
  color: var(--p-bg);
}
[data-testid="stTab"][aria-selected="true"] p { color: var(--p-bg); }
@media (max-width: 640px) {
  [data-testid="stTab"] { padding: 0 12px; height: 36px; }
  [data-testid="stTab"] p { font-size: 14px; }
}

[data-testid="stWidgetLabel"] p {
  font-size: 13px;
  font-weight: 500;
  color: var(--p-muted);
}
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {
  transition: border-color 140ms var(--ease), box-shadow 140ms var(--ease);
}
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
  border-color: var(--p-accent) !important;
  box-shadow: 0 0 0 3px var(--p-accent-soft);
}
.st-key-interest_query input { font-size: 17px; height: 48px; }

.stButton button, .stDownloadButton button {
  min-height: 44px;
  font-weight: 500;
  transition: transform var(--m-out) var(--ease), background-color var(--m-out) var(--ease),
    border-color var(--m-out) var(--ease);
}
@media (hover: hover) and (pointer: fine) {
  .stButton button:hover {
    transform: translateY(-1px);
    background: var(--p-surface-2);
    border-color: var(--p-line-strong);
    color: var(--p-ink);
    transition-duration: var(--m-in);
  }
  .stButton button:active {
    transform: translateY(1px) scale(.985);
    transition-duration: var(--m-press);
  }
}
.stButton button:focus-visible, [data-testid="stTab"]:focus-visible, .ise-link:focus-visible {
  outline: 2px solid var(--p-accent);
  outline-offset: 2px;
  box-shadow: none;
}
[class*="st-key-example_"] button {
  justify-content: space-between;
  padding: 0 18px;
  background: var(--p-surface);
  border: 1px solid var(--p-line);
}
[class*="st-key-example_"] button > div { flex: 1; justify-content: flex-start; }
[class*="st-key-example_"] button::after {
  content: "\\2192";
  font-variant-numeric: tabular-nums;
  color: var(--p-muted);
  margin-left: 12px;
  transition: transform var(--m-out) var(--ease);
}
@media (hover: hover) and (pointer: fine) {
  [class*="st-key-example_"] button:hover::after {
    transform: translateX(3px);
    color: var(--p-accent);
    transition-duration: var(--m-in);
  }
}
.ise-hint {
  font-size: 14px;
  color: var(--p-muted);
  margin: 8px 0 12px 0;
}

.ise-results-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 16px;
  flex-wrap: wrap;
  font-size: 14px;
  color: var(--p-muted);
  margin: 8px 0 16px 0;
}
.ise-results-head b { color: var(--p-ink); font-weight: 500; }

[class*="st-key-hit_"] {
  background: var(--p-surface);
  border-color: var(--p-line) !important;
  border-radius: var(--r-md) !important;
  padding: 24px 24px 12px 24px;
  transition: border-color 180ms var(--ease);
}
[class*="st-key-hit_"]:hover { border-color: var(--p-line-strong) !important; }
.ise-card-head {
  display: grid;
  grid-template-columns: 44px 1fr auto;
  gap: 16px;
  align-items: start;
}
.ise-rank {
  font-variant-numeric: tabular-nums;
  font-size: 14px;
  color: var(--p-muted);
  padding-top: 4px;
}
.ise-card-title {
  font-family: var(--font-display);
  font-size: 21px;
  font-weight: 500;
  letter-spacing: -0.015em;
  line-height: 1.3;
  color: var(--p-ink);
  margin: 0;
}
.ise-meta {
  font-size: 14px;
  color: var(--p-muted);
  margin-top: 4px;
  line-height: 1.5;
}
.ise-sep { margin: 0 8px; opacity: 0.6; }
.ise-link {
  color: var(--p-ink-soft) !important;
  text-decoration: none !important;
  background-image: linear-gradient(currentColor, currentColor), linear-gradient(var(--p-line), var(--p-line));
  background-size: 0% 1px, 100% 1px;
  background-position: 0 100%, 0 100%;
  background-repeat: no-repeat;
  transition: background-size var(--m-out) var(--ease);
  white-space: nowrap;
}
.ise-link:hover { background-size: 100% 1px, 100% 1px; transition-duration: var(--m-in); }
.ise-score {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 6px;
  min-width: 96px;
  font-size: 13px;
  color: var(--p-muted);
  white-space: nowrap;
}
.ise-score b {
  font-variant-numeric: tabular-nums;
  font-size: 18px;
  font-weight: 500;
  color: var(--p-ink);
  margin-left: 6px;
}
.ise-meter {
  width: 96px;
  height: 4px;
  border-radius: 2px;
  background: var(--p-line);
  overflow: hidden;
}
.ise-meter span {
  display: block;
  height: 100%;
  background: var(--p-accent);
  border-radius: 2px;
}
.ise-passage {
  margin: 20px 0 8px 60px;
  padding: 2px 0 2px 16px;
  border-left: 1px solid var(--p-line-strong);
  font-size: 16px;
  line-height: 1.65;
  color: var(--p-ink-soft);
  max-width: 72ch;
  display: -webkit-box;
  -webkit-line-clamp: 4;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
[class*="st-key-hit_"] [data-testid="stExpander"] { margin-left: 60px; width: calc(100% - 60px); }
@media (max-width: 640px) {
  .ise-card-head { grid-template-columns: 1fr; gap: 8px; }
  .ise-rank { padding-top: 0; }
  .ise-score { align-items: flex-start; }
  .ise-passage { margin-left: 0; }
  [class*="st-key-hit_"] [data-testid="stExpander"] { margin-left: 0; width: 100%; }
  [class*="st-key-hit_"] { padding: 20px 16px 8px 16px; }
}

[data-testid="stExpander"] details {
  border: none;
  border-top: 1px solid var(--p-line);
  border-radius: 0;
  background: transparent;
}
[data-testid="stExpander"] summary { padding-left: 0; padding-right: 0; }
[data-testid="stExpander"] summary p { font-size: 14px; font-weight: 500; color: var(--p-ink-soft); }
[data-testid="stExpander"] summary:hover p { color: var(--p-ink); }
[data-testid="stSidebar"] [data-testid="stExpander"] details { border-bottom: 1px solid var(--p-line); }

.ise-intro {
  font-size: 16px;
  line-height: 1.6;
  color: var(--p-ink-soft);
  max-width: 68ch;
  margin: 0 0 4px 0;
}
.ise-h2 {
  font-family: var(--font-display);
  font-size: 24px;
  font-weight: 500;
  letter-spacing: -0.02em;
  color: var(--p-ink);
  margin: 48px 0 12px 0;
}

.ise-pills { display: flex; flex-wrap: wrap; gap: 8px; }
.ise-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 15px;
  line-height: 1;
  padding: 9px 14px;
  border-radius: 999px;
  border: 1px solid var(--p-line);
  color: var(--p-ink);
}
.ise-pill small {
  font-variant-numeric: tabular-nums;
  font-size: 13px;
  color: var(--p-muted);
}
.ise-pill-have { background: var(--p-surface-2); border-color: transparent; }
.ise-pill-have::before {
  content: "";
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--p-accent);
}
.ise-pill-gap { background: transparent; border-style: dashed; border-color: var(--p-line-strong); }
[class*="st-key-gap_panel_"] {
  background: var(--p-surface);
  border-color: var(--p-line) !important;
  border-radius: var(--r-md) !important;
  padding: 20px;
}
.ise-panel-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin: 0 0 16px 0;
}
.ise-panel-head span:first-child {
  font-family: var(--font-display);
  font-size: 19px;
  font-weight: 500;
  letter-spacing: -0.01em;
  color: var(--p-ink);
}
.ise-count {
  font-variant-numeric: tabular-nums;
  font-size: 15px;
  color: var(--p-muted);
}
[data-testid="stMultiSelectTagsContainer"] > span > span {
  background: var(--p-surface-2) !important;
  border: 1px solid var(--p-line-strong);
  color: var(--p-ink) !important;
}
[data-testid="stMultiSelectTagsContainer"] > span > span * { color: var(--p-ink) !important; }
[data-testid="stCaptionContainer"] { opacity: 1; color: var(--p-muted); }
[data-testid="stMain"] [data-testid="stCaptionContainer"] { font-size: 15px; line-height: 1.6; }
.ise-empty { color: var(--p-muted); font-size: 15px; line-height: 1.55; }

[data-testid="stProgress"] [role="progressbar"] > div > div { background: var(--p-line); }
[data-testid="stProgress"] p { font-size: 15px; color: var(--p-ink-soft); }

.ise-evidence {
  display: grid;
  grid-template-columns: minmax(0, 260px) minmax(0, 1fr);
  gap: 24px;
  padding: 16px 0;
  border-top: 1px solid var(--p-line);
}
.ise-evidence:last-child { border-bottom: 1px solid var(--p-line); }
.ise-evidence-src b {
  display: block;
  font-weight: 500;
  font-size: 15px;
  line-height: 1.35;
  color: var(--p-ink);
}
.ise-evidence-src .ise-meta { margin-top: 4px; }
.ise-evidence-text {
  font-size: 16px;
  line-height: 1.65;
  color: var(--p-ink-soft);
}
.ise-hit {
  background: none;
  color: var(--p-ink);
  font-weight: 600;
  padding: 0;
  text-decoration: underline;
  text-decoration-color: var(--p-accent);
  text-decoration-thickness: 2px;
  text-underline-offset: 4px;
}
@media (max-width: 760px) {
  .ise-evidence { grid-template-columns: 1fr; gap: 8px; }
}

.se-doc .se-sent { font-size: 16px; line-height: 1.75; color: var(--p-ink-soft); }
.se-doc .se-knowledge { background: var(--p-accent-soft); border: 1px solid rgba(122, 74, 44, 0.55); }
.se-doc .se-skill { background: rgba(42, 38, 34, 0.04); border: 1px dashed rgba(42, 38, 34, 0.45); }
.se-doc .se-tag {
  font-variant-numeric: tabular-nums;
  font-size: 0.72em;
  font-weight: 500;
  letter-spacing: 0;
  text-transform: lowercase;
  color: var(--p-accent-ink);
}
.se-doc .se-tag::first-letter { text-transform: uppercase; }
.se-doc .se-tag-knowledge { background: var(--p-accent); }
.se-doc .se-tag-skill { background: #665e55; }
.se-doc .se-legend { font-size: 14px; color: var(--p-muted); margin: 12px 0 16px 0; }
</style>
"""

EXAMPLE_QUERIES = (
    "Machine learning with Python",
    "Web apps with React",
    "Data analysis with SQL",
)

SEP = '<span class="ise-sep" aria-hidden="true">·</span>'


def _esc(text: str) -> str:
    return html.escape(text or "", quote=True)


def _source_link_html(url: str, *, is_bundled: bool) -> str:
    if not is_safe_http_url(url):
        return ""
    hint = "Snapshot link from 2024; it may have expired" if is_bundled else "Original listing"
    return (
        f'<a class="ise-link" href="{_esc(url)}" target="_blank" rel="noopener noreferrer" '
        f'title="{hint}">Source&nbsp;↗</a>'
    )


def _meta_html(parts: list[str]) -> str:
    return SEP.join(p for p in parts if p)


def _highlight_surface(sentence: str, surface: str) -> str:
    escaped = _esc(sentence)
    if not surface:
        return escaped
    pattern = re.compile(re.escape(_esc(surface)), re.IGNORECASE)
    return pattern.sub(lambda m: f'<mark class="ise-hit">{m.group(0)}</mark>', escaped, count=1)


def _evidence_html(examples, *, is_bundled: bool) -> str:
    rows = []
    for ev in examples:
        meta = _meta_html([
            _esc(ev.company),
            _source_link_html(ev.source_url, is_bundled=is_bundled),
        ])
        rows.append(
            '<div class="ise-evidence">'
            f'<div class="ise-evidence-src"><b>{_esc(ev.title or "Untitled posting")}</b>'
            f'<div class="ise-meta">{meta}</div></div>'
            f'<div class="ise-evidence-text">{_highlight_surface(ev.sentence, ev.surface)}</div>'
            "</div>"
        )
    return "".join(rows)


def _render_evidence(examples, *, is_bundled: bool, first: int = 8, limit: int = 30) -> None:
    shown = examples[:first]
    st.markdown(_evidence_html(shown, is_bundled=is_bundled), unsafe_allow_html=True)
    rest = examples[first:limit]
    if rest:
        with st.expander(f"Show {len(rest)} more sentences"):
            st.markdown(_evidence_html(rest, is_bundled=is_bundled), unsafe_allow_html=True)
    if len(examples) > limit:
        st.caption(f"Showing {limit} of {len(examples)} sentences.")


def _display_label(sf: SkillFrequency, known: frozenset[str]) -> str:
    if sf.canonical in known:
        return sf.canonical
    return sf.display_name


def _date_range_label(postings: list[Posting]) -> str:
    dates = sorted(p.listed_date for p in postings if p.listed_date)
    if not dates:
        return "Dates unavailable"
    if dates[0] == dates[-1]:
        return dates[0]
    return f"{dates[0]} to {dates[-1]}"


def _posting_label(p: Posting) -> str:
    parts = [p.title or "Untitled"]
    if p.company:
        parts.append(p.company)
    return " — ".join(parts)


def _set_example_query(text: str) -> None:
    st.session_state["interest_query"] = text


def _period_label(postings: list[Posting]) -> str:
    months = sorted({p.listed_date[:7] for p in postings if p.listed_date and len(p.listed_date) >= 7})
    if not months:
        return ""
    try:
        first = datetime.strptime(months[0], "%Y-%m")
        last = datetime.strptime(months[-1], "%Y-%m")
    except ValueError:
        return ""
    if first == last:
        return first.strftime("%B %Y")
    if first.year == last.year:
        return f"{first.strftime('%B')} to {last.strftime('%B %Y')}"
    return f"{first.strftime('%B %Y')} to {last.strftime('%B %Y')}"


def _hero_html(collection: str | None = None) -> str:
    target = collection or "internship postings"
    return (
        '<div class="ise-hero">'
        "<h1>Find tech internships by the work you want to do</h1>"
        f"<p>Describe what you enjoy in plain words and search {_esc(target)}. "
        "See which skills they ask for, and check them against your own.</p></div>"
    )


def _render_find_internships(
    postings: list[Posting],
    spans_by_posting: dict[str, list[CharSpan]] | None,
    retriever_name: str,
    *,
    is_bundled: bool,
    upload_key: str | None,
) -> None:
    col_q, col_k = st.columns([5, 1], vertical_alignment="bottom")
    with col_q:
        query = st.text_input(
            "What do you want to work on?",
            placeholder="Describe the work, projects or tools you enjoy, then press Enter",
            key="interest_query",
        )
    with col_k:
        options = [k for k in (5, 10, 20) if k <= max(1, len(postings))] or [len(postings)]
        top_k = st.selectbox("Results", options=options, index=0, key="search_top_k")

    if not query.strip():
        st.markdown('<p class="ise-hint">Or start from one of these searches</p>', unsafe_allow_html=True)
        cols = st.columns(len(EXAMPLE_QUERIES))
        for i, (col, example) in enumerate(zip(cols, EXAMPLE_QUERIES)):
            col.button(
                example,
                on_click=_set_example_query,
                args=(example,),
                width="stretch",
                key=f"example_{i}",
            )
        return

    try:
        if is_bundled:
            retriever = _get_bundled_retriever(
                retriever_name, _postings_signature(postings), postings
            )
        else:
            retriever = _get_user_retriever(upload_key or "upload", retriever_name, postings)
        hits = retriever.search(query.strip(), k=int(top_k))
    except ImportError:
        st.error("The search module is not available.")
        return
    except Exception as exc:
        st.error(
            f"Could not run {RETRIEVER_LABELS.get(retriever_name, retriever_name)} search: {exc}. "
            "Try a TF-IDF search method in the sidebar."
        )
        return

    if not hits:
        st.info("No matching postings were found. Try broader keywords.")
        return

    by_id = {p.id: p for p in postings}
    st.markdown(
        '<div class="ise-results-head">'
        f"<span><b>Top {len(hits)}</b> of {len(postings)} postings</span>"
        f"<span>Ranked by {_esc(RETRIEVER_LABELS.get(retriever_name, retriever_name))}</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    for rank, hit in enumerate(hits, start=1):
        posting = by_id.get(hit.posting_id)
        if posting is None:
            continue
        a = max(0, min(hit.start, len(posting.text)))
        b = max(a, min(hit.end, len(posting.text)))
        passage = _esc(posting.text[a:b].strip()).replace("\n", "<br>")
        meta = _meta_html([
            _esc(posting.company),
            _esc(posting.location),
            _esc(posting.listed_date),
            _source_link_html(posting.source_url, is_bundled=is_bundled),
        ])
        fill = max(0.0, min(1.0, float(hit.score))) * 100
        with st.container(border=True, key=f"hit_{rank}"):
            st.markdown(
                '<div class="ise-card-head">'
                f'<span class="ise-rank">{rank:02d}</span>'
                f'<div><p class="ise-card-title">{_esc(posting.title) or "Untitled posting"}</p>'
                f'<div class="ise-meta">{meta}</div></div>'
                '<div class="ise-score" title="Similarity between your query and the best-matching passage">'
                f"<span>match <b>{hit.score:.2f}</b></span>"
                f'<span class="ise-meter"><span style="width:{fill:.0f}%"></span></span></div>'
                "</div>"
                + (f'<div class="ise-passage">{passage}</div>' if passage else ""),
                unsafe_allow_html=True,
            )
            with st.expander("Full posting with highlighted skills"):
                if spans_by_posting is None:
                    st.text(posting.text)
                else:
                    posting_spans = spans_by_posting.get(posting.id, [])
                    if not posting_spans:
                        st.caption("The current extractor found no skills in this posting.")
                    st.markdown(render_posting_html(posting, posting_spans), unsafe_allow_html=True)


def _render_skill_overview(
    postings: list[Posting],
    spans_by_posting: dict[str, list[CharSpan]] | None,
    *,
    is_bundled: bool,
) -> None:
    st.caption(
        f"The skills asked for most often across {len(postings)} postings. Each skill counts once per "
        "posting. These figures describe this collection only, not the whole internship market."
    )

    if spans_by_posting is None:
        st.warning("Skill extraction is unavailable because no extractor could be loaded.")
        return

    ctrl_left, ctrl_right = st.columns([3, 1], vertical_alignment="bottom")
    with ctrl_left:
        label_choice = st.radio(
            "Show",
            options=[KNOWLEDGE, SKILL],
            index=0,
            horizontal=True,
            format_func=lambda x: "Knowledge: tools, languages, fields" if x == KNOWLEDGE else "Skills: abilities",
            help="Skills are longer phrases that rarely repeat word for word, so their counts are lower.",
            key="overview_label",
        )
    with ctrl_right:
        top_n = st.slider("How many", min_value=5, max_value=30, value=15, key="overview_top_n")

    freqs = skill_frequencies(postings, spans_by_posting, label=label_choice)
    if not freqs:
        st.info("No skills of this type were found in this collection.")
        return

    known = known_canonicals()
    rows = [
        {
            "Skill": _display_label(sf, known),
            "Proportion": sf.proportion,
            "Postings": sf.count,
            "Label": f"{sf.proportion:.0%}",
            "Forms": ", ".join(sf.surface_forms[:5]),
        }
        for sf in freqs[:top_n]
    ]
    df = pd.DataFrame(rows)
    x_max = min(1.0, max(0.1, float(df["Proportion"].max()) * 1.15))
    base = alt.Chart(df).encode(
        y=alt.Y(
            "Skill:N",
            sort="-x",
            title=None,
            axis=alt.Axis(
                labelLimit=260,
                ticks=False,
                domain=False,
                labelFont="Outfit",
                labelFontSize=14,
                labelColor="#2a2622",
                labelPadding=12,
            ),
        ),
        x=alt.X("Proportion:Q", title=None, axis=None, scale=alt.Scale(domain=[0, x_max])),
        tooltip=[
            alt.Tooltip("Skill:N"),
            alt.Tooltip("Postings:Q", title="Postings"),
            alt.Tooltip("Label:N", title="Share"),
            alt.Tooltip("Forms:N", title="Written as"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, color="#7a4a2c", size=16)
    labels = base.mark_text(
        align="left", dx=8, fontSize=13, font="Outfit", color="#665e55"
    ).encode(text="Label:N")
    chart = (
        (bars + labels)
        .properties(height=max(200, 30 * len(df)), background="transparent")
        .configure_view(stroke=None)
    )
    st.altair_chart(chart, width="stretch")

    st.markdown('<h3 class="ise-h2">Where each skill is mentioned</h3>', unsafe_allow_html=True)
    freq_labels = [f"{_display_label(sf, known)} ({sf.count} postings)" for sf in freqs]
    selected_idx = st.selectbox(
        "Skill",
        options=list(range(len(freqs))),
        format_func=lambda i: freq_labels[i],
        key="overview_selected_skill",
    )
    selected = freqs[selected_idx]
    if len(selected.surface_forms) > 1:
        st.caption("Written as: " + ", ".join(selected.surface_forms))
    _render_evidence(selected.examples, is_bundled=is_bundled)


def _pills_html(items, total: int, css_class: str) -> str:
    known = known_canonicals()
    pills = []
    for item in items:
        name = item.canonical if item.canonical in known else item.display_name
        count = f"<small>{item.count}/{total}</small>" if total > 1 else ""
        pills.append(f'<span class="ise-pill {css_class}">{_esc(name)}{count}</span>')
    return f'<div class="ise-pills">{"".join(pills)}</div>'


def _panel_head(title: str, count: int) -> str:
    return f'<div class="ise-panel-head"><span>{_esc(title)}</span><span class="ise-count">{count}</span></div>'


def _render_skill_gap(
    postings: list[Posting],
    spans_by_posting: dict[str, list[CharSpan]] | None,
    *,
    is_bundled: bool,
) -> None:
    st.caption(
        "Compare the skills you have with the ones mentioned in postings you pick. This is for career "
        "exploration only; it does not measure your chances of being hired."
    )

    if spans_by_posting is None:
        st.warning("Skill extraction is unavailable because no extractor could be loaded.")
        return

    user_input = st.text_input(
        "Your skills, separated by commas",
        placeholder="e.g. Python, SQL, Git, JavaScript, Machine Learning",
        key="gap_user_skills",
    )

    id_to_posting = {p.id: p for p in postings}
    posting_ids = [p.id for p in postings]
    default_selection = posting_ids[:1] if posting_ids else []

    sel_col, lbl_col = st.columns([3, 1], vertical_alignment="bottom")
    with sel_col:
        selected_ids = st.multiselect(
            "Postings to compare with",
            options=posting_ids,
            default=default_selection,
            format_func=lambda pid: _posting_label(id_to_posting[pid]),
            key="gap_selected_postings",
        )
    with lbl_col:
        gap_label_choice = st.selectbox(
            "Compare",
            options=[KNOWLEDGE, SKILL, "ALL"],
            index=0,
            format_func=lambda v: {"ALL": "Both", KNOWLEDGE: "Knowledge", SKILL: "Skills"}[v],
            key="gap_label",
        )

    if not selected_ids:
        st.info("Pick at least one posting to compare with.")
        return

    selected_postings = [id_to_posting[pid] for pid in selected_ids]
    selected_spans = {pid: spans_by_posting.get(pid, []) for pid in selected_ids}
    label_filter = None if gap_label_choice == "ALL" else gap_label_choice
    gap = skill_gap(user_input, selected_spans, postings=selected_postings, label=label_filter)

    if not gap.matched and not gap.additional:
        st.info("The selected postings have no extracted skills of this type.")
        return

    total = len(selected_postings)
    mentioned = len(gap.matched) + len(gap.additional)
    if user_input.strip():
        st.progress(
            len(gap.matched) / mentioned if mentioned else 0.0,
            text=f"You have {len(gap.matched)} of the {mentioned} skills these postings mention",
        )

    col_m, col_a = st.columns(2)
    with col_m, st.container(border=True, key="gap_panel_have", height="stretch"):
        st.markdown(_panel_head("You already have", len(gap.matched)), unsafe_allow_html=True)
        if gap.matched:
            st.markdown(_pills_html(gap.matched, total, "ise-pill-have"), unsafe_allow_html=True)
        elif user_input.strip():
            st.markdown('<div class="ise-empty">None of your skills appear in these postings.</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="ise-empty">Enter your skills above to see which ones match.</div>',
                        unsafe_allow_html=True)
    with col_a, st.container(border=True, key="gap_panel_explore", height="stretch"):
        st.markdown(_panel_head("Skills to explore", len(gap.additional)), unsafe_allow_html=True)
        if gap.additional:
            st.markdown(_pills_html(gap.additional, total, "ise-pill-gap"), unsafe_allow_html=True)
        else:
            st.markdown('<div class="ise-empty">You already have every skill these postings mention.</div>',
                        unsafe_allow_html=True)

    if gap.user_only:
        st.caption("Not mentioned in these postings: " + ", ".join(gap.user_only))

    items = list(gap.additional) + list(gap.matched)
    if items:
        known = known_canonicals()
        st.markdown('<h3 class="ise-h2">Where each skill is mentioned</h3>', unsafe_allow_html=True)
        idx = st.selectbox(
            "Skill to inspect",
            options=list(range(len(items))),
            format_func=lambda i: items[i].canonical if items[i].canonical in known else items[i].display_name,
            key="gap_inspect",
        )
        _render_evidence(items[idx].examples, is_bundled=is_bundled, first=6, limit=10)


def main() -> None:
    st.set_page_config(
        page_title="Internship Skill Explorer",
        layout="wide",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)
    hero_slot = st.empty()
    hero_slot.markdown(_hero_html(), unsafe_allow_html=True)

    with st.sidebar:
        st.markdown(
            '<div class="ise-brand"><span class="ise-mark" aria-hidden="true"></span>'
            "Internship Skill Explorer</div>",
            unsafe_allow_html=True,
        )
        collection_choice = st.radio(
            "Postings",
            options=["Bundled postings", "Upload CSV"],
            index=0,
            key="collection_mode",
        )

        uploaded_result: IngestResult | None = None
        upload_key: str | None = None
        is_bundled = collection_choice == "Bundled postings"

        if not is_bundled:
            uploaded_file = st.file_uploader(
                "Upload a CSV file",
                type=["csv"],
                help=(
                    "Required column: description. Optional: title, company, location, "
                    "source_url, listed_date."
                ),
                key="csv_uploader",
            )
            st.caption("Uploaded postings stay in memory only and are never saved.")
            if uploaded_file is not None:
                raw_bytes = uploaded_file.getvalue()
                upload_key = hashlib.sha256(raw_bytes).hexdigest()[:20]
                uploaded_result = read_uploaded_csv(raw_bytes)

        available_ext, ext_error = _discover_extractors()
        selected_extractor: str | None = None
        if available_ext:
            selected_extractor = st.selectbox(
                "Skill extractor",
                options=available_ext,
                index=0,
                format_func=lambda name: EXTRACTOR_LABELS.get(name, name),
                key="extractor_choice",
            )
        else:
            st.warning(ext_error or "No skill extractors available.")

        selected_retriever = st.selectbox(
            "Search method",
            options=list(RETRIEVER_OPTIONS),
            index=0,
            format_func=lambda name: RETRIEVER_LABELS.get(name, name),
            key="retriever_choice",
        )
        status_slot = st.empty()
        with st.expander("About the data"):
            st.caption(BUNDLED_ATTRIBUTION)

    postings: list[Posting] = []
    status_parts: list[str] = []
    if is_bundled:
        if not POSTINGS.exists():
            st.error(
                f"Bundled postings file not found at `{POSTINGS}`. "
                "Run `scripts/build_postings.py` or switch to **Upload CSV** in the sidebar."
            )
            return
        try:
            postings = _load_bundled_postings(str(POSTINGS), POSTINGS.stat().st_mtime_ns)
        except Exception as exc:
            st.error(f"Could not read bundled postings: {exc}")
            return
        status_parts.extend([f"{len(postings)} postings", _date_range_label(postings)])
        period = _period_label(postings)
        collection = f"{len(postings)} LinkedIn internship postings" + (f" from {period}" if period else "")
    else:
        if uploaded_result is None:
            st.info(
                "Upload a CSV file in the sidebar to explore your own postings. "
                "A sample file is included at `data/sample_upload.csv`."
            )
            return
        for err in uploaded_result.errors:
            st.error(err)
        if uploaded_result.warnings:
            with st.expander(f"Upload notices ({len(uploaded_result.warnings)})", expanded=not uploaded_result.postings):
                for warn in uploaded_result.warnings:
                    st.warning(warn)
        if not uploaded_result.postings:
            return
        postings = uploaded_result.postings
        status_parts.append(f"{len(postings)} uploaded postings")
        collection = f"your {len(postings)} uploaded postings"

    spans_by_posting: dict[str, list[CharSpan]] | None = None
    if selected_extractor is not None:
        try:
            if is_bundled:
                stamp = model_fingerprint(selected_extractor, models_dir=MODELS, data_dir=DATA)
                spans_by_posting, n_cached, n_live = _get_bundled_predictions(
                    selected_extractor,
                    stamp,
                    _postings_signature(postings),
                    postings,
                )
                if n_live == 0 and n_cached > 0:
                    status_parts.append("skills precomputed")
                elif n_cached > 0:
                    status_parts.append(f"{n_cached} precomputed, {n_live} computed live")
                else:
                    status_parts.append("skills computed live")
            else:
                spans_by_posting = _get_user_predictions(
                    upload_key or "upload", selected_extractor, postings
                )
        except Exception as exc:
            st.error(
                f"Could not run extractor {EXTRACTOR_LABELS.get(selected_extractor, selected_extractor)}: "
                f"{exc}. Try another extractor in the sidebar."
            )
            spans_by_posting = None
    status_slot.caption("  \n".join(status_parts))

    hero_slot.markdown(_hero_html(collection), unsafe_allow_html=True)

    tab_find, tab_overview, tab_gap = st.tabs(["Find internships", "Skill overview", "Skill gap"])
    with tab_find:
        _render_find_internships(
            postings,
            spans_by_posting,
            selected_retriever,
            is_bundled=is_bundled,
            upload_key=upload_key,
        )
    with tab_overview:
        _render_skill_overview(postings, spans_by_posting, is_bundled=is_bundled)
    with tab_gap:
        _render_skill_gap(postings, spans_by_posting, is_bundled=is_bundled)


if __name__ == "__main__":
    main()
