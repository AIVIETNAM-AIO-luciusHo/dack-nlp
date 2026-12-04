import pytest

from src.correct import rules


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    syl = {"tôi": 500, "tuổi": 400, "tuối": 1, "đi": 300, "di": 5, "học": 300, "hoc": 1, "ngoại": 200, "ngoai": 1}
    (d / "vi_syllables.txt").write_text("".join(f"{k}\t{v}\n" for k, v in syl.items()), encoding="utf-8")
    (d / "vi_corpus.txt").write_text("tôi đi học\nngoại tuổi\n" * 50, encoding="utf-8")
    (d / "labels.txt").write_text("images/a.jpg\ttôi đi học\n", encoding="utf-8")
    s = tmp_path / "splits"
    s.mkdir()
    for n in ("val", "test"):
        (s / f"{n}.txt").write_text("images/a.jpg\n", encoding="utf-8")
    monkeypatch.setattr(rules, "_MODEL", rules.build(d, s, tmp_path / "c.pkl"))


def test_empty_and_punct(tiny):
    assert rules.correct("") == ""
    assert rules.correct("1930, ... !") == "1930, ... !"


def test_fixes_missing_marks(tiny):
    assert rules.correct("toi hoc") == "tôi học"
    assert rules.correct("ngoai") == "ngoại"


def test_case_preserved(tiny):
    assert rules.correct("NGOAI") == "NGOẠI"
    assert rules.correct("Ngoai") == "Ngoại"


def test_idempotent_and_clean_text_kept(tiny):
    t = "tôi ngoại, học."
    assert rules.correct(t) == t
    once = rules.correct("toi ngoai")
    assert rules.correct(once) == once


def test_heldout_lines_filtered_from_bigrams(tiny):
    assert rules._MODEL["dropped"] == 50  # 50 dòng "tôi đi học" trùng nhãn val/test bị bỏ
