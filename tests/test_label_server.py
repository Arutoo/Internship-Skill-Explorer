"""Tests for tools/label_server.py: HTTP round trips, security headers, validation, seq ordering, agreement."""
from __future__ import annotations

import http.client
import json
import sys
import threading
from pathlib import Path

import pytest

from skillexplorer.schema import KNOWLEDGE, SKILL, Posting, save_postings
from skillexplorer.textprep import make_posting, posting_tokens

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import label_server  # noqa: E402


def _setup_fixture_env(tmp_path: Path):
    p1 = make_posting(
        "post_1",
        "Data Science Intern",
        "Write Python scripts daily. Communicate findings clearly.",
        company="Acme",
        location="Remote",
        split="test",
    )
    p2 = make_posting(
        "post_2",
        "Software Engineer Intern",
        "Build React apps with TypeScript.",
        company="Beta",
        location="NYC",
        split="test",
    )
    p3 = make_posting(
        "post_dev",
        "Dev Posting",
        "Analyze SQL tables.",
        company="Gamma",
        location="SF",
        split="dev",
    )
    postings_path = tmp_path / "postings.jsonl"
    save_postings(postings_path, [p1, p2, p3])

    queries_path = tmp_path / "queries.json"
    queries_path.write_text(
        json.dumps(
            [
                {"id": "q01", "split": "dev", "text": "I want to write Python scripts."},
                {"id": "q02", "split": "test", "text": "I want to build React apps."},
            ]
        ),
        encoding="utf-8",
    )

    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir()
    pool_path = ann_dir / "relevance_pool.json"
    pool_path.write_text(
        json.dumps({"q01": ["post_1", "post_dev"], "q02": ["post_2", "post_1"]}),
        encoding="utf-8",
    )
    return {
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "postings_path": postings_path,
        "queries_path": queries_path,
        "ann_dir": ann_dir,
        "pool_path": pool_path,
    }


def _find_sub(text: str, sub: str) -> tuple[int, int]:
    idx = text.index(sub)
    return idx, idx + len(sub)


def test_annotator_name_validation():
    assert label_server.validate_annotator("a1") == "a1"
    assert label_server.validate_annotator("student_01-final") == "student_01-final"
    for bad in ("", "../a1", "a/b", "a b", "a.json", "a\\b", "annotator!"):
        with pytest.raises(ValueError):
            label_server.validate_annotator(bad)


def test_span_validation_rules():
    p = make_posting(
        "p1",
        "Intern",
        "Write Python scripts daily. Communicate findings clearly.",
        split="test",
    )
    s_write_py = _find_sub(p.text, "Write Python scripts")
    s_py = _find_sub(p.text, "Python")
    s_scripts = _find_sub(p.text, "scripts")
    s_comm = _find_sub(p.text, "Communicate findings")

    valid = label_server.validate_spans(
        p,
        [
            {"start": s_py[0], "end": s_py[1], "label": KNOWLEDGE},
            {"start": s_write_py[0], "end": s_write_py[1], "label": SKILL},
            {"start": s_comm[0], "end": s_comm[1], "label": SKILL},
        ],
    )
    assert len(valid) == 3

    with pytest.raises(ValueError, match="Overlapping SKILL"):
        label_server.validate_spans(
            p,
            [
                {"start": s_write_py[0], "end": s_write_py[1], "label": SKILL},
                {"start": s_scripts[0], "end": s_scripts[1], "label": SKILL},
            ],
        )

    with pytest.raises(ValueError, match="crosses sentence boundary"):
        label_server.validate_spans(
            p,
            [{"start": s_py[0], "end": s_comm[1], "label": SKILL}],
        )

    with pytest.raises(ValueError, match="token boundary"):
        label_server.validate_spans(
            p,
            [{"start": s_py[0] + 1, "end": s_py[1], "label": KNOWLEDGE}],
        )

    with pytest.raises(ValueError, match="Invalid label"):
        label_server.validate_spans(
            p,
            [{"start": s_py[0], "end": s_py[1], "label": "OTHER"}],
        )


def test_atomic_write_refuses_empty_overwrite(tmp_path: Path):
    target = tmp_path / "spans_a1.json"
    label_server._atomic_write_json(
        target, {"annotator": "a1", "guideline_version": 1, "postings": {"p1": {"done": True, "spans": []}}}
    )
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        label_server._atomic_write_json(
            target, {"annotator": "a1", "guideline_version": 1, "postings": {}}
        )
    assert "p1" in json.loads(target.read_text(encoding="utf-8"))["postings"]


def test_http_server_roundtrip_security_and_out_of_order_saves(tmp_path: Path):
    env = _setup_fixture_env(tmp_path)
    store = label_server.LabelStore(
        annotator="a1",
        annotations_dir=env["ann_dir"],
        postings_path=env["postings_path"],
        queries_path=env["queries_path"],
        pool_path=env["pool_path"],
    )
    server = label_server.create_server(store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def req(method: str, path: str, body: dict | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        hdrs = {"Host": f"127.0.0.1:{port}"}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
            hdrs["Content-Length"] = str(len(payload))
        if headers:
            hdrs.update(headers)
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, raw

    try:
        status, _ = req("GET", "/api/annotate/init", headers={"Host": "evil.example.com"})
        assert status == 403
        status, _ = req("GET", "/api/annotate/init", headers={"Origin": "http://evil.example.com"})
        assert status == 403
        status, _ = req("GET", "/api/annotate/init", headers={"Origin": f"http://localhost:{port}"})
        assert status == 200

        status, html_ann = req("GET", "/annotate")
        assert status == 200
        assert b"http://" not in html_ann and b"https://" not in html_ann
        status, html_jdg = req("GET", "/judge")
        assert status == 200
        assert b"http://" not in html_jdg and b"https://" not in html_jdg

        status, raw = req("GET", "/api/annotate/init")
        assert status == 200
        init_data = json.loads(raw)
        assert [p["id"] for p in init_data["postings"]] == ["post_1", "post_2"]

        p1 = env["p1"]
        s_write_py = _find_sub(p1.text, "Write Python scripts")
        s_py = _find_sub(p1.text, "Python")
        status, raw = req(
            "POST",
            "/api/annotate/save",
            {
                "posting_id": "post_1",
                "done": True,
                "spans": [
                    {"start": s_write_py[0], "end": s_write_py[1], "label": SKILL},
                    {"start": s_py[0], "end": s_py[1], "label": KNOWLEDGE},
                ],
                "seq": 2,
                "client_id": "tab-1",
            },
        )
        assert status == 200
        saved_resp = json.loads(raw)
        assert saved_resp["applied"] is True
        assert saved_resp["text_sha1"] == label_server.text_sha1(p1.text)

        status, raw = req(
            "POST",
            "/api/annotate/save",
            {
                "posting_id": "post_1",
                "done": False,
                "spans": [{"start": s_py[0], "end": s_py[1], "label": KNOWLEDGE}],
                "seq": 1,
                "client_id": "tab-1",
            },
        )
        assert status == 200
        stale_resp = json.loads(raw)
        assert stale_resp["applied"] is False
        assert stale_resp["stale"] is True
        assert len(stale_resp["spans"]) == 2
        assert stale_resp["done"] is True

        disk = json.loads((env["ann_dir"] / "spans_a1.json").read_text(encoding="utf-8"))
        assert disk["annotator"] == "a1"
        assert disk["guideline_version"] == label_server.GUIDELINE_VERSION
        assert disk["postings"]["post_1"]["done"] is True
        assert disk["postings"]["post_1"]["text_sha1"] == label_server.text_sha1(p1.text)
        assert len(disk["postings"]["post_1"]["spans"]) == 2

        status, raw = req("GET", "/api/annotate/posting?id=post_1")
        assert status == 200
        reloaded = json.loads(raw)
        assert reloaded["done"] is True
        assert len(reloaded["spans"]) == 2

        s_scripts = _find_sub(p1.text, "scripts")
        status, _ = req(
            "POST",
            "/api/annotate/save",
            {
                "posting_id": "post_1",
                "done": True,
                "spans": [
                    {"start": s_write_py[0], "end": s_write_py[1], "label": SKILL},
                    {"start": s_scripts[0], "end": s_scripts[1], "label": SKILL},
                ],
                "seq": 3,
                "client_id": "tab-1",
            },
        )
        assert status == 400

        status, raw = req("GET", "/api/judge/init")
        assert status == 200
        j_init = json.loads(raw)
        assert "tfidf" not in raw.decode("utf-8") and "sbert" not in raw.decode("utf-8")
        assert [q["id"] for q in j_init["queries"]] == ["q02"]

        status, raw = req(
            "POST",
            "/api/judge/save",
            {"query_id": "q01", "posting_id": "post_1", "relevant": 1, "seq": 2, "client_id": "j-1"},
        )
        assert status == 200
        assert json.loads(raw)["applied"] is True

        status, raw = req(
            "POST",
            "/api/judge/save",
            {"query_id": "q01", "posting_id": "post_1", "relevant": 0, "seq": 1, "client_id": "j-1"},
        )
        assert status == 200
        assert json.loads(raw)["applied"] is False

        status, raw = req(
            "POST",
            "/api/judge/save",
            {"query_id": "q01", "posting_id": "post_dev", "relevant": 0, "seq": 3, "client_id": "j-1"},
        )
        assert status == 200

        rel_disk = json.loads((env["ann_dir"] / "relevance_a1.json").read_text(encoding="utf-8"))
        assert rel_disk == {"q01": {"post_1": 1, "post_dev": 0}}
    finally:
        server.shutdown()
        server.server_close()


def test_agreement_hand_computed_synthetic(tmp_path: Path, capsys):
    p1 = make_posting("p1", "Intern", "Write Python and SQL code. Work independently", split="test")
    p2 = make_posting("p2", "Other", "Use Java daily.", split="test")
    toks, _ = posting_tokens(p1)
    assert sum(len(s) for s in toks) == 8

    s_write_code = _find_sub(p1.text, "Write Python and SQL code")
    s_work_ind = _find_sub(p1.text, "Work independently")
    s_python = _find_sub(p1.text, "Python")
    s_sql = _find_sub(p1.text, "SQL")

    spans_a1 = {
        "annotator": "a1",
        "guideline_version": 1,
        "postings": {
            "p1": {
                "done": True,
                "text_sha1": label_server.text_sha1(p1.text),
                "spans": [
                    {"start": s_write_code[0], "end": s_write_code[1], "label": SKILL},
                    {"start": s_work_ind[0], "end": s_work_ind[1], "label": SKILL},
                    {"start": s_python[0], "end": s_python[1], "label": KNOWLEDGE},
                    {"start": s_sql[0], "end": s_sql[1], "label": KNOWLEDGE},
                ],
            },
            "p2": {"done": True, "text_sha1": label_server.text_sha1(p2.text), "spans": []},
        },
    }
    spans_a2 = {
        "annotator": "a2",
        "guideline_version": 1,
        "postings": {
            "p1": {
                "done": True,
                "text_sha1": label_server.text_sha1(p1.text),
                "spans": [
                    {"start": s_write_code[0], "end": s_write_code[1], "label": SKILL},
                    {"start": s_python[0], "end": s_python[1], "label": KNOWLEDGE},
                ],
            },
            "p2": {"done": False, "text_sha1": label_server.text_sha1(p2.text), "spans": []},
        },
    }

    report = label_server.compute_agreement(spans_a1, spans_a2, {"p1": p1, "p2": p2})
    assert report["shared_done_postings"] == ["p1"]

    assert report["per_label"][SKILL]["exact_span_f1"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert report["per_label"][KNOWLEDGE]["exact_span_f1"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert report["micro_exact_span_f1"] == pytest.approx(2.0 / 3.0, abs=1e-6)

    assert report["per_label"][SKILL]["token_cohens_kappa"] == pytest.approx(5.0 / 13.0, abs=1e-6)

    assert report["per_label"][KNOWLEDGE]["token_cohens_kappa"] == pytest.approx(0.6, abs=1e-6)

    postings_path = tmp_path / "postings.jsonl"
    save_postings(postings_path, [p1, p2])
    ann_dir = tmp_path / "ann"
    ann_dir.mkdir()
    (ann_dir / "spans_a1.json").write_text(json.dumps(spans_a1), encoding="utf-8")
    (ann_dir / "spans_a2.json").write_text(json.dumps(spans_a2), encoding="utf-8")

    rc = label_server.main(
        [
            "--agreement",
            "a1",
            "a2",
            "--annotations-dir",
            str(ann_dir),
            "--postings-file",
            str(postings_path),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "0.6667" in out
    assert "0.6000" in out


def test_second_server_for_same_annotator_keeps_earlier_work(tmp_path):
    label_env = _setup_fixture_env(tmp_path)
    def store():
        return label_server.LabelStore(annotator="a1", annotations_dir=label_env["ann_dir"], postings_path=label_env["postings_path"],
                          queries_path=label_env["queries_path"], pool_path=label_env["pool_path"])

    first, second = store(), store()
    first.save_posting_spans(posting_id="post_1", done=True, spans=[])
    second.save_posting_spans(posting_id="post_2", done=True, spans=[])
    assert set(json.loads(first.spans_path.read_text(encoding="utf-8"))["postings"]) == {"post_1", "post_2"}


def test_labels_for_changed_posting_text_are_refused(tmp_path):
    label_env = _setup_fixture_env(tmp_path)
    path = label_env["ann_dir"] / "spans_a1.json"
    entry = {"done": True, "text_sha1": "0" * 40, "spans": []}
    path.write_text(json.dumps({"annotator": "a1", "guideline_version": 1, "postings": {"post_1": entry}}), encoding="utf-8")
    with pytest.raises(ValueError, match="different version"):
        label_server.LabelStore(annotator="a1", annotations_dir=label_env["ann_dir"], postings_path=label_env["postings_path"],
                   queries_path=label_env["queries_path"], pool_path=label_env["pool_path"])
