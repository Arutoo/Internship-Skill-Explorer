import os
import shutil

from app.precomputed import model_fingerprint
from app.streamlit_app import _plain
from skillexplorer.normalize import canonical


def test_posting_text_is_not_interpreted_as_markdown():
    assert _plain("$20 to $30") == r"\$20 to \$30"
    assert _plain("![x](http://a)") == r"\!\[x\]\(http\://a\)"
    assert _plain("a\nb") == "a  \nb"


def test_fingerprint_survives_copying_but_not_retraining(tmp_path):
    a = tmp_path / "a" / "bert"
    a.mkdir(parents=True)
    weights = bytearray(os.urandom(3 * 1024 * 1024))
    (a / "model.safetensors").write_bytes(weights)
    before = model_fingerprint("bert", models_dir=tmp_path / "a")

    shutil.copytree(tmp_path / "a", tmp_path / "b")
    os.utime(tmp_path / "b" / "bert" / "model.safetensors", (1, 1))
    assert model_fingerprint("bert", models_dir=tmp_path / "b") == before

    (a / "model.safetensors").write_bytes(os.urandom(len(weights)))
    assert model_fingerprint("bert", models_dir=tmp_path / "a") != before


def test_stray_function_words_are_not_counted_as_skills():
    assert canonical("and", "SKILL") == ""
    assert canonical("Go", "KNOWLEDGE") == "Go"
    assert canonical("R", "KNOWLEDGE") == "R"
