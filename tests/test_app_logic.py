"""Unit tests for normalization, aggregation, CSV ingestion, highlighting, and cache validation."""
from __future__ import annotations

import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

from skillexplorer.paths import DATA, ROOT

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.precomputed import model_fingerprint, predictions_path, resolve_predictions, save_predictions
from skillexplorer.aggregate import skill_frequencies, skill_gap
from skillexplorer.highlight import render_posting_html, render_sentence_html
from skillexplorer.ingest import is_safe_http_url, read_uploaded_csv
from skillexplorer.normalize import canonical, clean_surface
from skillexplorer.schema import KNOWLEDGE, SKILL, CharSpan, TokenSpan
from skillexplorer.textprep import make_posting


class _StrictTagStackParser(HTMLParser):
    """Verify that every opened tag is closed in strict LIFO order."""

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.mark_count = 0
        self.tag_texts: list[str] = []
        self._in_tag_badge = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("style",):
            self.stack.append(tag)
            return
        self.stack.append(tag)
        if tag == "mark":
            self.mark_count += 1
        attr_dict = dict(attrs)
        cls = attr_dict.get("class") or ""
        if tag == "span" and "se-tag" in cls:
            self._in_tag_badge = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "span" and self._in_tag_badge:
            self._in_tag_badge = False
        if not self.stack:
            self.errors.append(f"Unexpected closing tag </{tag}>")
            return
        top = self.stack.pop()
        if top != tag:
            self.errors.append(f"Mismatched closing tag </{tag}> for <{top}>")

    def handle_data(self, data: str) -> None:
        if self._in_tag_badge and data.strip():
            self.tag_texts.append(data.strip())


@pytest.mark.parametrize(
    "surface,expected",
    [
        ("JS", "JavaScript"),
        ("js", "JavaScript"),
        ("JavaScript", "JavaScript"),
        ("Amazon Web Services", "AWS"),
        ("amazon-web-services", "AWS"),
        ("aws", "AWS"),
        ("aws )", "AWS"),
        ("sklearn", "scikit-learn"),
        ("scikit-learn", "scikit-learn"),
        ("SCIKIT LEARN", "scikit-learn"),
        ("ML", "Machine Learning"),
        ("machine learning", "Machine Learning"),
        ("PowerBI", "Power BI"),
        ("MS Excel", "Excel"),
        ("Postgres", "PostgreSQL"),
        ("k8s", "Kubernetes"),
        (". net", ".NET"),
        (".NET", ".NET"),
        ("C++", "C++"),
        ("C#", "C#"),
    ],
)
def test_canonical_known_aliases(surface: str, expected: str) -> None:
    assert canonical(surface, KNOWLEDGE) == expected


@pytest.mark.parametrize(
    "distinct_group",
    [
        ("Java", "JavaScript"),
        ("C", "C++", "C#"),
        ("SQL", "MySQL", "PostgreSQL", "NoSQL", "SQLite", "SQL Server"),
        ("Git", "GitHub", "GitLab"),
        ("HTML", "CSS"),
        ("React", "React Native"),
        ("Spring", "Spring Boot"),
        ("Spark", "PySpark"),
    ],
)
def test_canonical_must_not_merge_distinct_skills(distinct_group: tuple[str, ...]) -> None:
    mapped = [canonical(term, KNOWLEDGE) for term in distinct_group]
    assert len(set(mapped)) == len(distinct_group), f"Unexpected merge in {distinct_group} -> {mapped}"


def test_canonical_unknown_phrases_stay_visible_and_group_case_insensitively() -> None:
    a = canonical("  Data Modeling! ", KNOWLEDGE)
    b = canonical("data modeling", KNOWLEDGE)
    c = canonical("(Data Modeling),", KNOWLEDGE)
    assert a == b == c == "data modeling"
    assert canonical("   ... , ; ", KNOWLEDGE) == ""
    assert clean_surface("(C++),") == "C++"
    assert clean_surface("  .NET. ") == ".NET"


def test_skill_frequencies_once_per_posting_and_hand_computed_proportions() -> None:
    p1 = make_posting(
        "p1",
        "ML Intern",
        "Use Python daily. Write Python scripts and python tests. Know JS and JavaScript.",
        company="Alpha",
        source_url="https://example.com/p1",
        listed_date="2024-03-01",
    )
    p2 = make_posting(
        "p2",
        "Cloud Intern",
        "Deploy Python apps on Amazon Web Services.",
        company="Beta",
        source_url="https://example.com/p2",
        listed_date="2024-03-02",
    )
    p3 = make_posting(
        "p3",
        "Data Intern",
        "Manage AWS pipelines on AWS. Build Data Modeling layers.",
        company="Gamma",
        source_url="https://example.com/p3",
        listed_date="2024-03-03",
    )
    p4 = make_posting(
        "p4",
        "Analytics Intern",
        "Work on data modeling and build scalable dashboards.",
        company="Delta",
        source_url="https://example.com/p4",
        listed_date="2024-03-04",
    )
    postings = [p1, p2, p3, p4]

    def span_of(p, needle: str, label: str, start_from: int = 0) -> CharSpan:
        idx = p.text.index(needle, start_from)
        return CharSpan(idx, idx + len(needle), label, needle)

    spans_by_posting = {
        "p1": [
            span_of(p1, "Python", KNOWLEDGE, 0),
            span_of(p1, "Python", KNOWLEDGE, 12),
            span_of(p1, "python", KNOWLEDGE, 25),
            span_of(p1, "JS", KNOWLEDGE),
            span_of(p1, "JavaScript", KNOWLEDGE),
        ],
        "p2": [
            span_of(p2, "Python", KNOWLEDGE),
            span_of(p2, "Amazon Web Services", KNOWLEDGE),
        ],
        "p3": [
            span_of(p3, "AWS", KNOWLEDGE, 0),
            span_of(p3, "AWS", KNOWLEDGE, 15),
            span_of(p3, "Data Modeling", KNOWLEDGE),
        ],
        "p4": [
            span_of(p4, "data modeling", KNOWLEDGE),
            span_of(p4, "build scalable dashboards", SKILL),
        ],
    }

    kn_freqs = skill_frequencies(postings, spans_by_posting, label=KNOWLEDGE)
    by_canon = {sf.canonical: sf for sf in kn_freqs}

    assert by_canon["Python"].count == 2
    assert by_canon["Python"].proportion == pytest.approx(0.5)
    assert by_canon["Python"].display_name == "Python"

    assert by_canon["AWS"].count == 2
    assert by_canon["AWS"].proportion == pytest.approx(0.5)
    assert by_canon["AWS"].display_name == "AWS"

    assert by_canon["JavaScript"].count == 1
    assert by_canon["JavaScript"].proportion == pytest.approx(0.25)

    assert by_canon["data modeling"].count == 2
    assert by_canon["data modeling"].proportion == pytest.approx(0.5)
    assert by_canon["data modeling"].display_name == "Data Modeling"
    assert len(by_canon["data modeling"].examples) == 2

    assert "build scalable dashboards" not in by_canon
    sk_freqs = skill_frequencies(postings, spans_by_posting, label=SKILL)
    assert len(sk_freqs) == 1
    assert sk_freqs[0].canonical == "build scalable dashboards"
    assert sk_freqs[0].proportion == pytest.approx(0.25)


def test_skill_gap_matches_aliases_and_preserves_evidence() -> None:
    p1 = make_posting("p1", "Frontend Intern", "Build apps with JavaScript, React, and Docker.", company="Acme")
    spans = {
        "p1": [
            CharSpan(p1.text.index("JavaScript"), p1.text.index("JavaScript") + 10, KNOWLEDGE, "JavaScript"),
            CharSpan(p1.text.index("React"), p1.text.index("React") + 5, KNOWLEDGE, "React"),
            CharSpan(p1.text.index("Docker"), p1.text.index("Docker") + 6, KNOWLEDGE, "Docker"),
        ]
    }
    gap = skill_gap("JS, Rust", spans, postings=[p1], label=KNOWLEDGE)
    assert gap.matched_skills == ["JavaScript"]
    assert set(gap.additional_skills) == {"React", "Docker"}
    assert gap.user_only == ["Rust"]
    assert gap.matched[0].examples[0].posting_id == "p1"

    flat_gap = skill_gap(["sklearn"], [CharSpan(0, 12, KNOWLEDGE, "scikit-learn"), CharSpan(14, 17, KNOWLEDGE, "SQL")])
    assert flat_gap.matched_skills == ["scikit-learn"]
    assert flat_gap.additional_skills == ["SQL"]


def test_sample_upload_csv_loads_cleanly() -> None:
    sample_path = DATA / "sample_upload.csv"
    assert sample_path.exists()
    res = read_uploaded_csv(sample_path.read_bytes())
    assert res.ok
    assert res.warnings == []
    assert len(res.postings) == 5
    assert all(p.split == "user" for p in res.postings)
    assert all(is_safe_http_url(p.source_url) for p in res.postings)


def test_ingest_utf8_bom_and_column_variants() -> None:
    csv_text = (
        "\ufeffJob Title,Company Name,Job Location,Posted Date,Job Posting URL,Job Description\n"
        '"Data Intern","Demo Co","NYC","2024-04-01","https://example.com/1","Work with Python and SQL."\n'
    )
    res = read_uploaded_csv(csv_text.encode("utf-8"))
    assert res.ok
    assert res.encoding == "utf-8-sig"
    assert len(res.postings) == 1
    p = res.postings[0]
    assert p.title == "Data Intern"
    assert p.company == "Demo Co"
    assert p.location == "NYC"
    assert p.listed_date == "2024-04-01"
    assert p.source_url == "https://example.com/1"
    assert p.split == "user"


def test_ingest_cp1252_encoding() -> None:
    raw = (
        "title,description\r\n"
        "Software Intern,\x93Build APIs \x97 Python & SQL\x94\r\n"
    ).encode("latin1")
    res = read_uploaded_csv(raw)
    assert res.ok
    assert res.encoding == "cp1252"
    assert len(res.postings) == 1
    assert any("cp1252" in w.lower() for w in res.warnings)
    assert "Build APIs" in res.postings[0].text


def test_ingest_empty_rows_duplicates_and_bad_urls() -> None:
    csv_text = (
        "title,company,source_url,description\n"
        ",,,\n"
        '"Intern A","Co A","javascript:alert(1)","Use Python and Docker."\n'
        '"Intern A","Co A","https://example.com/dup","Use Python and Docker."\n'
        '"Empty Desc","Co B","https://example.com/empty","   "\n'
        '"","Co C","https://example.com/notitle","Use Java and Git."\n'
    )
    res = read_uploaded_csv(csv_text.encode("utf-8"))
    assert res.ok
    assert len(res.postings) == 2
    assert res.postings[0].source_url == ""
    assert res.postings[1].title.startswith("Untitled posting")
    joined = "\n".join(res.warnings)
    assert "empty row" in joined.lower()
    assert "non-http(s)" in joined.lower()
    assert "duplicate" in joined.lower()
    assert "empty" in joined.lower()


def test_ingest_missing_required_column_and_oversized_limits() -> None:
    missing = read_uploaded_csv(b"title,company\nIntern,Acme\n")
    assert not missing.ok
    assert any("description" in e.lower() for e in missing.errors)

    too_big_file = read_uploaded_csv(b"description\n" + b"a" * 500, max_file_bytes=200)
    assert not too_big_file.ok
    assert any("too large" in e.lower() for e in too_big_file.errors)

    many_rows = "title,description\n" + "\n".join(f"Role {i},Unique posting body number {i}." for i in range(6))
    capped = read_uploaded_csv(many_rows.encode("utf-8"), max_rows=3)
    assert capped.ok
    assert len(capped.postings) == 3
    assert any("maximum limit" in w.lower() for w in capped.warnings)

    long_desc = "title,description\nLong Role," + ("Python " * 100)
    truncated = read_uploaded_csv(long_desc.encode("utf-8"), max_chars_per_posting=120)
    assert truncated.ok
    assert len(truncated.postings[0].text) <= 120
    assert any("truncated" in w.lower() for w in truncated.warnings)


def test_highlight_escapes_script_payload() -> None:
    p = make_posting("xss", "XSS Test", "Use <script>alert('xss')</script> and Python safely.")
    assert "<script>" in p.text
    start = p.text.index("<script>")
    end = p.text.index("</script>") + len("</script>")
    spans = [CharSpan(start, end, KNOWLEDGE, p.text[start:end])]

    rendered = render_posting_html(p, spans)
    assert "<script>" not in rendered
    assert "</script>" not in rendered
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in rendered


def test_highlight_nested_and_overlapping_spans_are_valid_and_accessible() -> None:
    p = make_posting("n1", "ML Intern", "Build machine learning models using Python and PyTorch.")
    sent_text = p.text
    skill_s = sent_text.index("Build machine learning models using Python")
    skill_e = skill_s + len("Build machine learning models using Python")
    kn_s = sent_text.index("Python")
    kn_e = kn_s + len("Python")

    spans = [
        CharSpan(skill_s, skill_e, SKILL, sent_text[skill_s:skill_e]),
        CharSpan(kn_s, kn_e, KNOWLEDGE, "Python"),
    ]
    rendered = render_posting_html(p, spans, include_styles=False, include_legend=False)

    parser = _StrictTagStackParser()
    parser.feed(rendered)
    assert parser.errors == []
    assert parser.stack == []
    assert parser.mark_count == 2
    assert "KNOWLEDGE" in parser.tag_texts
    assert "SKILL" in parser.tag_texts
    assert "se-skill" in rendered and "se-knowledge" in rendered

    overlap_html = render_sentence_html(
        "abcdefghij",
        0,
        10,
        [CharSpan(0, 6, SKILL, "abcdef"), CharSpan(4, 10, KNOWLEDGE, "efghij")],
    )
    parser2 = _StrictTagStackParser()
    parser2.feed(overlap_html)
    assert parser2.errors == []
    assert parser2.stack == []


class _FakeExtractor:
    name = "fake_model"

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.calls = 0

    def predict(self, sentences: list[list[str]]) -> list[list[TokenSpan]]:
        self.calls += 1
        out: list[list[TokenSpan]] = []
        for toks in sentences:
            spans = [TokenSpan(i, i + 1, KNOWLEDGE) for i, t in enumerate(toks) if t.lower() == "python"]
            out.append(spans)
        return out


def test_precomputed_cache_reuses_valid_and_invalidates_on_hash_or_model_change(tmp_path: Path) -> None:
    model_dir = tmp_path / "models" / "fake_model"
    model_dir.mkdir(parents=True)
    cfg = model_dir / "config.json"
    cfg.write_text('{"version": 1}', encoding="utf-8")

    p1 = make_posting("1", "Role 1", "Know Python.")
    p2 = make_posting("2", "Role 2", "Use Python daily.")
    ext = _FakeExtractor(model_dir)

    stamp1 = model_fingerprint("fake_model", ext, models_dir=tmp_path / "models", data_dir=tmp_path)
    assert stamp1.startswith("sha256:")

    pred_file = predictions_path("fake_model", processed_dir=tmp_path / "processed")
    initial = {
        "1": [CharSpan(p1.text.index("Python"), p1.text.index("Python") + 6, KNOWLEDGE, "Python")],
        "2": [CharSpan(p2.text.index("Python"), p2.text.index("Python") + 6, KNOWLEDGE, "Python")],
    }
    save_predictions(pred_file, "fake_model", stamp1, [p1, p2], initial)

    resolved, cached, live = resolve_predictions(
        [p1, p2],
        "fake_model",
        ext,
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        data_dir=tmp_path,
    )
    assert (cached, live) == (2, 0)
    assert ext.calls == 0
    assert resolved["1"][0].text == "Python"

    p2_changed = make_posting("2", "Role 2", "Use Python and SQL daily.")
    resolved2, cached2, live2 = resolve_predictions(
        [p1, p2_changed],
        "fake_model",
        ext,
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        data_dir=tmp_path,
    )
    assert (cached2, live2) == (1, 1)
    assert ext.calls == 1

    cfg.write_text('{"version": 2}', encoding="utf-8")
    resolved3, cached3, live3 = resolve_predictions(
        [p1, p2],
        "fake_model",
        ext,
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        data_dir=tmp_path,
    )
    assert (cached3, live3) == (0, 2)
    assert ext.calls == 3
    assert len(resolved3["1"]) == 1
