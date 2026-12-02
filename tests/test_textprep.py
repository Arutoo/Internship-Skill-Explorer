import pytest

from skillexplorer.textprep import clean_text, make_posting, posting_tokens, split_sentences, tokenize


@pytest.mark.parametrize("raw,want", [
    ("ResponsibilitiesUnderstand data", "Responsibilities\nUnderstand data"),
    ("Know JavaScript, PySpark and GitHub", "Know JavaScript, PySpark and GitHub"),
    ("OpenCVExperience", "OpenCV\nExperience"),
    ("SQLExperience", "SQL\nExperience"),
    ("SQLite and MLOps", "SQLite and MLOps"),
    ("a fast environment.Eagerness to learn", "a fast environment.\nEagerness to learn"),
    ("<p>Use C++ &amp; C#</p>", "Use C++ & C#"),
    ("mail jane.doe@corp.com or (555) 123-4567", "mail [EMAIL] or [PHONE]"),
])
def test_clean(raw, want):
    assert clean_text(raw) == want


def test_technical_tokens_stay_whole():
    s = "C++, C#, .NET, Node.js, CI/CD and R&D."
    toks = [s[a:b] for a, b in tokenize(s)]
    assert [t for t in toks if len(t) > 1] == ["C++", "C#", ".NET", "Node.js", "CI/CD", "and", "R&D"]


def test_sentences_respect_abbreviations():
    s = "Use tools, e.g. Python. Write tests.\nLearn"
    assert [s[a:b] for a, b in split_sentences(s)] == ["Use tools, e.g. Python.", "Write tests.", "Learn"]


def test_token_offsets_point_into_posting_text():
    p = make_posting("1", "T", "Know Python.  Use SQLExperience daily")
    toks, offs = posting_tokens(p)
    for ts, os in zip(toks, offs):
        assert ts == [p.text[a:b] for a, b in os]
