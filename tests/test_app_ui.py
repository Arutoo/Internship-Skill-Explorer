"""Streamlit AppTest smoke tests for all three views (Find internships, Skill overview, Skill gap)."""
from __future__ import annotations

import sys

from streamlit.testing.v1 import AppTest

from skillexplorer.paths import ROOT
from skillexplorer.schema import KNOWLEDGE, SKILL, TokenSpan

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APP_PATH = str(ROOT / "app" / "streamlit_app.py")


class _FakeExtractor:
    name = "dictionary"

    def predict(self, sentences: list[list[str]]) -> list[list[TokenSpan]]:
        out: list[list[TokenSpan]] = []
        for toks in sentences:
            spans: list[TokenSpan] = []
            for i, tok in enumerate(toks):
                if tok.lower() in {"python", "sql", "aws", "javascript", "react", "docker"}:
                    spans.append(TokenSpan(i, i + 1, KNOWLEDGE))
                elif tok.lower() == "build" and i + 1 < len(toks):
                    spans.append(TokenSpan(i, i + 2, SKILL))
            out.append(spans)
        return out


def test_app_smoke_all_views_real_modules() -> None:
    """Smoke-test all 3 views with the real bundled postings, real extractors, and real TF-IDF retriever."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    assert at.selectbox(key="retriever_choice").value == "sbert"
    all_captions = " ".join(c.value for c in at.caption)
    assert "arshkon/linkedin-job-postings" in all_captions
    assert "expired" in all_captions.lower()

    assert at.radio(key="overview_label").value == KNOWLEDGE
    assert "not the whole internship market" in all_captions.lower()
    assert "career exploration" in all_captions.lower()

    at.selectbox(key="retriever_choice").set_value("tfidf_passage")
    at.text_input(key="interest_query").set_value("Python machine learning data pipelines")
    at.run()
    assert not at.exception
    cards = [m.value for m in at.markdown if 'class="ise-card-title"' in m.value]
    assert len(cards) == 5
    assert all("match " in c for c in cards)

    at.radio(key="overview_label").set_value(SKILL)
    at.run()
    assert not at.exception

    at.text_input(key="gap_user_skills").set_value("Python, JS, SQL")
    at.run()
    assert not at.exception
    headings = " ".join(m.value for m in at.markdown)
    assert "You already have" in headings
    assert "Skills to explore" in headings


def test_app_extractor_priority_prefers_jobbert_then_bert_then_dictionary(monkeypatch) -> None:
    """Verify extractor default ordering when neural extractors are reported available."""
    import skillexplorer.extractors as ext_mod

    monkeypatch.setattr(ext_mod, "available_extractors", lambda *a, **kw: ["dictionary", "bert", "jobbert"])
    monkeypatch.setattr(ext_mod, "load_extractor", lambda name, *a, **kw: _FakeExtractor())

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception
    assert at.selectbox(key="extractor_choice").value == "jobbert"


def test_app_upload_mode_disables_sbert_disk_cache(monkeypatch) -> None:
    """Verify helper passes allow_disk_cache=False -> cache=False for user uploads."""
    import app.streamlit_app as app_mod
    import skillexplorer.retrieval as ret_mod

    recorded: dict[str, object] = {}

    def _spy_load_retriever(name, postings, **kwargs):
        recorded["name"] = name
        recorded["kwargs"] = kwargs
        return ret_mod.TfidfPassageRetriever(postings)

    monkeypatch.setattr(ret_mod, "load_retriever", _spy_load_retriever)
    app_mod._call_load_retriever("sbert", [], allow_disk_cache=False)
    assert recorded["name"] == "sbert"
    assert recorded["kwargs"]["cache"] is False
    assert recorded["kwargs"]["device"] == "cpu"
