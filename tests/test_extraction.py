"""Unit tests for extraction metrics, dictionary, NER windowing/decoding, and evaluation."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from skillexplorer.dictionary import DictionaryExtractor
from skillexplorer.extractors import available_extractors, load_extractor
from skillexplorer.metrics import span_scores
from skillexplorer.ner import (
    TAG2ID,
    decode_window_predictions,
    encode_sentence_windows,
)
from skillexplorer.paths import MODELS, ROOT
from skillexplorer.schema import CharSpan, KNOWLEDGE, SKILL, TokenSpan, save_postings
from skillexplorer.textprep import make_posting, tokenize

SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_extraction  # noqa: E402


def test_metrics_empty_cases():
    empty = span_scores([], [])
    for mode in ("exact", "partial"):
        for key in (SKILL, KNOWLEDGE, "micro"):
            assert empty[mode][key] == {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
            }

    empty_sents = span_scores([[], []], [[], []])
    assert empty_sents["exact"]["micro"]["f1"] == 0.0
    assert empty_sents["partial"]["micro"]["f1"] == 0.0

    with pytest.raises(ValueError):
        span_scores([[]], [[], []])


def test_metrics_hand_computed_exact_and_partial():
    gold = [
        [TokenSpan(0, 3, SKILL), TokenSpan(4, 5, KNOWLEDGE)],
        [TokenSpan(0, 5, SKILL)],
    ]
    pred = [
        [TokenSpan(1, 3, SKILL), TokenSpan(4, 5, KNOWLEDGE), TokenSpan(6, 7, KNOWLEDGE)],
        [TokenSpan(0, 2, SKILL), TokenSpan(3, 5, SKILL)],
    ]

    scores = span_scores(gold, pred)

    assert scores["exact"][SKILL]["tp"] == 0
    assert scores["exact"][SKILL]["fp"] == 3
    assert scores["exact"][SKILL]["fn"] == 2
    assert scores["exact"][SKILL]["f1"] == pytest.approx(0.0)

    assert scores["exact"][KNOWLEDGE]["tp"] == 1
    assert scores["exact"][KNOWLEDGE]["fp"] == 1
    assert scores["exact"][KNOWLEDGE]["fn"] == 0
    assert scores["exact"][KNOWLEDGE]["precision"] == pytest.approx(0.5)
    assert scores["exact"][KNOWLEDGE]["recall"] == pytest.approx(1.0)
    assert scores["exact"][KNOWLEDGE]["f1"] == pytest.approx(2.0 / 3.0)

    assert scores["exact"]["micro"]["tp"] == 1
    assert scores["exact"]["micro"]["fp"] == 4
    assert scores["exact"]["micro"]["fn"] == 2
    assert scores["exact"]["micro"]["precision"] == pytest.approx(0.2)
    assert scores["exact"]["micro"]["recall"] == pytest.approx(1.0 / 3.0)
    assert scores["exact"]["micro"]["f1"] == pytest.approx(0.25)

    assert scores["partial"][SKILL]["tp"] == 2
    assert scores["partial"][SKILL]["fp"] == 1
    assert scores["partial"][SKILL]["fn"] == 0
    assert scores["partial"][SKILL]["precision"] == pytest.approx(2.0 / 3.0)
    assert scores["partial"][SKILL]["recall"] == pytest.approx(1.0)
    assert scores["partial"][SKILL]["f1"] == pytest.approx(0.8)

    assert scores["partial"][KNOWLEDGE]["tp"] == 1
    assert scores["partial"][KNOWLEDGE]["fp"] == 1
    assert scores["partial"][KNOWLEDGE]["fn"] == 0

    assert scores["partial"]["micro"]["tp"] == 3
    assert scores["partial"]["micro"]["fp"] == 2
    assert scores["partial"]["micro"]["fn"] == 0
    assert scores["partial"]["micro"]["precision"] == pytest.approx(0.6)
    assert scores["partial"]["micro"]["recall"] == pytest.approx(1.0)
    assert scores["partial"]["micro"]["f1"] == pytest.approx(0.75)


def test_metrics_partial_no_double_credit_and_label_mismatch():
    gold = [[TokenSpan(0, 2, KNOWLEDGE), TokenSpan(3, 5, KNOWLEDGE)]]
    pred = [[TokenSpan(0, 5, KNOWLEDGE)]]
    sc = span_scores(gold, pred)
    assert sc["partial"][KNOWLEDGE]["tp"] == 1
    assert sc["partial"][KNOWLEDGE]["fp"] == 0
    assert sc["partial"][KNOWLEDGE]["fn"] == 1

    sc_touch = span_scores([[TokenSpan(0, 2, SKILL)]], [[TokenSpan(2, 4, SKILL)]])
    assert sc_touch["partial"][SKILL]["tp"] == 0

    sc_lbl = span_scores([[TokenSpan(0, 2, SKILL)]], [[TokenSpan(0, 2, KNOWLEDGE)]])
    assert sc_lbl["exact"]["micro"]["tp"] == 0
    assert sc_lbl["partial"]["micro"]["tp"] == 0


def test_metrics_works_with_char_spans():
    gold = [[CharSpan(0, 6, KNOWLEDGE, "Python"), CharSpan(11, 25, SKILL, "problem solving")]]
    pred = [[CharSpan(0, 6, KNOWLEDGE, "PYTHON"), CharSpan(11, 18, SKILL, "problem")]]
    sc = span_scores(gold, pred)
    assert sc["exact"][KNOWLEDGE]["tp"] == 1
    assert sc["exact"][SKILL]["tp"] == 0
    assert sc["partial"][SKILL]["tp"] == 1
    assert sc["partial"]["micro"]["f1"] == pytest.approx(1.0)


def _toks(text: str) -> list[str]:
    return [text[a:b] for a, b in tokenize(text)]


def test_dictionary_technical_punctuation_and_case_sensitivity():
    ext = DictionaryExtractor()
    assert ext.name == "dictionary"

    s1 = _toks("Build backends in C++, C#, Node.js, .NET and CI/CD pipelines.")
    spans1 = ext.predict([s1])[0]
    found1 = {(" ".join(s1[s.start : s.end]), s.label) for s in spans1}
    assert ("C++", KNOWLEDGE) in found1
    assert ("C#", KNOWLEDGE) in found1
    assert ("Node.js", KNOWLEDGE) in found1
    assert (".NET", KNOWLEDGE) in found1
    assert ("CI/CD pipelines", KNOWLEDGE) in found1
    assert ("CI/CD", KNOWLEDGE) not in found1

    s2 = _toks("We will go fast in spring and excel with swift work, or use Go, Spring, Excel, Swift, R and C.")
    spans2 = ext.predict([s2])[0]
    matched_texts = [" ".join(s2[s.start : s.end]) for s in spans2]
    for should_hit in ("Go", "Spring", "Excel", "Swift", "R", "C"):
        assert should_hit in matched_texts
    for should_miss in ("go", "spring", "excel", "swift"):
        assert should_miss not in matched_texts


def test_dictionary_longest_match_and_empty_sentences():
    ext = DictionaryExtractor(
        entries=[
            ("Spring", KNOWLEDGE),
            ("Spring Boot", KNOWLEDGE),
            ("communication skills", SKILL),
            ("skills", SKILL),
        ]
    )
    preds = ext.predict([[], ["Use", "Spring", "Boot", "and", "communication", "skills"], []])
    assert len(preds) == 3
    assert preds[0] == []
    assert preds[2] == []
    assert preds[1] == [
        TokenSpan(1, 3, KNOWLEDGE),
        TokenSpan(4, 6, SKILL),
    ]


def test_extractors_registry(tmp_path: Path):
    assert available_extractors(models_dir=tmp_path) == ["dictionary"]
    with pytest.raises(FileNotFoundError):
        load_extractor("bert", models_dir=tmp_path)
    with pytest.raises(ValueError):
        load_extractor("nonexistent", models_dir=tmp_path)

    (tmp_path / "bert").mkdir()
    (tmp_path / "bert" / "config.json").write_text("{}", encoding="utf-8")
    assert available_extractors(models_dir=tmp_path) == ["dictionary", "bert"]


class _DummyWordPieceTokenizer:
    """Fast deterministic tokenizer for unit-testing window alignment without downloads."""

    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0

    def __call__(self, words, add_special_tokens=False, **_kwargs):
        out = []
        for w in words:
            if not w:
                out.append([])
            elif len(w) > 6:
                out.append([10, 11, 12])
            else:
                out.append([20])
        return {"input_ids": out}


def test_long_sentence_windowing_and_decoder_alignment():
    tok = _DummyWordPieceTokenizer()
    long_words = ["longword" if i % 3 == 0 else "tok" for i in range(180)]
    long_words[50] = ""
    sentences = [[], long_words, ["write", "Python", "code", "now"]]

    gold_sk = [
        [],
        ["O"] * 180,
        ["B", "I", "I", "O"],
    ]
    gold_kn = [
        [],
        ["O"] * 180,
        ["O", "B", "O", "O"],
    ]
    for a, b in ((0, 3), (45, 48), (90, 95), (175, 179)):
        gold_sk[1][a] = "B"
        for i in range(a + 1, b):
            gold_sk[1][i] = "I"
    for a, b in ((10, 11), (120, 122), (178, 180)):
        gold_kn[1][a] = "B"
        for i in range(a + 1, b):
            gold_kn[1][i] = "I"

    windows = []
    for s_idx, words in enumerate(sentences):
        wins = encode_sentence_windows(
            words,
            tok,
            sent_idx=s_idx,
            max_length=32,
            stride=8,
            tags_skill=gold_sk[s_idx],
            tags_knowledge=gold_kn[s_idx],
        )
        for w in wins:
            assert len(w.input_ids) <= 32
        windows.extend(wins)

    long_wins = [w for w in windows if w.sent_idx == 1]
    assert len(long_wins) > 5

    labeled_words = []
    for w in long_wins:
        assert w.labels_skill is not None
        for word_idx, seq_pos in w.word_positions:
            if w.labels_skill[seq_pos] != -100:
                labeled_words.append(word_idx)
    assert sorted(labeled_words) == [i for i in range(180) if long_words[i]]

    sk_preds, kn_preds = [], []
    for w in windows:
        sk_row = [0] * len(w.input_ids)
        kn_row = [0] * len(w.input_ids)
        for word_idx, seq_pos in w.word_positions:
            sk_row[seq_pos] = TAG2ID[gold_sk[w.sent_idx][word_idx]]
            kn_row[seq_pos] = TAG2ID[gold_kn[w.sent_idx][word_idx]]
        sk_preds.append(sk_row)
        kn_preds.append(kn_row)

    decoded = decode_window_predictions(
        n_sentences=len(sentences),
        sentence_lengths=[len(s) for s in sentences],
        windows=windows,
        skill_preds=sk_preds,
        knowledge_preds=kn_preds,
    )

    assert len(decoded) == 3
    assert decoded[0] == []
    assert TokenSpan(175, 179, SKILL) in decoded[1]
    assert TokenSpan(178, 180, KNOWLEDGE) in decoded[1]
    assert TokenSpan(90, 95, SKILL) in decoded[1]
    assert decoded[2] == [TokenSpan(0, 3, SKILL), TokenSpan(1, 2, KNOWLEDGE)]


@pytest.mark.parametrize("model_name", ["bert", "jobbert"])
def test_saved_transformer_cpu_offline(model_name: str):
    model_dir = MODELS / model_name
    if not (model_dir / "config.json").is_file():
        pytest.skip(f"Saved model not present at {model_dir}")

    from skillexplorer.ner import TransformerExtractor

    ext = TransformerExtractor(model_dir, device="cpu")
    assert ext.name == model_name
    long_sent = ["Experience", "with", "Python", "and", "SQL"] * 70
    sents = [[], ["Experience", "with", "Python", "and", "communication", "skills"], long_sent]
    preds = ext.predict(sents)
    assert len(preds) == 3
    assert preds[0] == []
    for sent, spans in zip(sents, preds):
        for s in spans:
            assert 0 <= s.start < s.end <= len(sent)
            assert s.label in (SKILL, KNOWLEDGE)
    assert any(s.start >= 260 for s in preds[2])


class _KeywordMockExtractor:
    def __init__(self, name: str, terms: dict[str, str]):
        self.name = name
        self._terms = {k.lower(): v for k, v in terms.items()}

    def predict(self, sentences: list[list[str]]) -> list[list[TokenSpan]]:
        out = []
        for toks in sentences:
            spans = []
            for i, t in enumerate(toks):
                lbl = self._terms.get(t.lower())
                if lbl:
                    spans.append(TokenSpan(i, i + 1, lbl))
            out.append(spans)
        return out


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def test_internship_eval_missing_and_empty_annotations(tmp_path: Path):
    postings_file = tmp_path / "postings.jsonl"
    save_postings(postings_file, [make_posting("p1", "Intern", "Use Python.", split="test")])
    out_file = tmp_path / "out.json"

    res = eval_extraction.evaluate_internship(
        annotations_dir=tmp_path / "no_such_dir",
        postings_path=postings_file,
        output_path=out_file,
    )
    assert res is None
    assert not out_file.exists()

    ann_file = tmp_path / "spans_a1.json"
    ann_file.write_text(
        json.dumps(
            {
                "annotator": "a1",
                "guideline_version": 1,
                "postings": {"p1": {"done": False, "text_sha1": "unused", "spans": []}},
            }
        ),
        encoding="utf-8",
    )
    res2 = eval_extraction.evaluate_internship(
        annotations_path=ann_file,
        postings_path=postings_file,
        output_path=out_file,
    )
    assert res2 is None
    assert not out_file.exists()


def test_internship_eval_synthetic_fixture_and_sha1_check(tmp_path: Path):
    p1 = make_posting("t1", "SWE Intern", "Use Python and SQL daily.", split="test")
    p2 = make_posting("t2", "ML Intern", "Build PyTorch models and troubleshoot.", split="test")
    p3 = make_posting("t3", "Data Intern", "Know Docker and Kubernetes.", split="test")
    p4 = make_posting("t4", "Pending Intern", "Know Java.", split="test")
    p_dev = make_posting("d1", "Dev Intern", "Know Rust.", split="dev")

    postings_file = tmp_path / "postings.jsonl"
    save_postings(postings_file, [p1, p2, p3, p4, p_dev])

    def _span(posting, word, label):
        idx = posting.text.index(word)
        return {"start": idx, "end": idx + len(word), "label": label}

    ann_payload = {
        "annotator": "synthetic",
        "guideline_version": 1,
        "postings": {
            "t1": {
                "done": True,
                "text_sha1": _sha1(p1.text),
                "spans": [_span(p1, "Python", KNOWLEDGE), _span(p1, "SQL", KNOWLEDGE)],
            },
            "t2": {
                "done": True,
                "text_sha1": _sha1(p2.text),
                "spans": [_span(p2, "PyTorch", KNOWLEDGE), _span(p2, "troubleshoot", SKILL)],
            },
            "t3": {
                "done": True,
                "text_sha1": _sha1(p3.text),
                "spans": [_span(p3, "Docker", KNOWLEDGE), _span(p3, "Kubernetes", KNOWLEDGE)],
            },
            "t4": {
                "done": False,
                "text_sha1": _sha1(p4.text),
                "spans": [_span(p4, "Java", KNOWLEDGE)],
            },
            "d1": {
                "done": True,
                "text_sha1": _sha1(p_dev.text),
                "spans": [_span(p_dev, "Rust", KNOWLEDGE)],
            },
        },
    }
    ann_file = tmp_path / "spans_synthetic.json"
    ann_file.write_text(json.dumps(ann_payload), encoding="utf-8")

    mock_extractors = {
        "dictionary": _KeywordMockExtractor("dictionary", {"python": KNOWLEDGE, "docker": KNOWLEDGE}),
        "bert": _KeywordMockExtractor(
            "bert",
            {"python": KNOWLEDGE, "sql": KNOWLEDGE, "pytorch": KNOWLEDGE, "docker": KNOWLEDGE},
        ),
        "jobbert": _KeywordMockExtractor(
            "jobbert",
            {
                "python": KNOWLEDGE,
                "sql": KNOWLEDGE,
                "pytorch": KNOWLEDGE,
                "troubleshoot": SKILL,
                "docker": KNOWLEDGE,
                "kubernetes": KNOWLEDGE,
            },
        ),
    }

    out_file = tmp_path / "extraction_internship.json"
    res = eval_extraction.evaluate_internship(
        annotations_path=ann_file,
        postings_path=postings_file,
        output_path=out_file,
        extractors=mock_extractors,
        n_bootstrap=500,
        bootstrap_seed=7,
    )

    assert res is not None
    assert out_file.is_file()
    assert res["n_postings"] == 3
    assert res["posting_ids"] == ["t1", "t2", "t3"]

    assert res["extractors"]["jobbert"]["exact"]["micro"]["f1"] == pytest.approx(1.0)
    assert res["extractors"]["bert"]["exact"]["micro"]["f1"] == pytest.approx(0.8)
    assert res["extractors"]["dictionary"]["exact"]["micro"]["f1"] == pytest.approx(0.5)

    boot = res["bootstrap_95ci"]["exact"]
    assert "jobbert_minus_bert" in boot["differences"]
    assert "bert_minus_dictionary" in boot["differences"]
    assert boot["differences"]["jobbert_minus_bert"]["point"] == pytest.approx(0.2)
    assert boot["differences"]["bert_minus_dictionary"]["point"] == pytest.approx(0.3)
    for ci in boot["extractors"].values():
        assert 0.0 <= ci["ci95_low"] <= ci["ci95_high"] <= 1.0

    ann_payload["postings"]["t1"]["text_sha1"] = "0" * 40
    bad_file = tmp_path / "spans_bad.json"
    bad_file.write_text(json.dumps(ann_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="text_sha1 mismatch"):
        eval_extraction.evaluate_internship(
            annotations_path=bad_file,
            postings_path=postings_file,
            output_path=None,
            extractors=mock_extractors,
        )
