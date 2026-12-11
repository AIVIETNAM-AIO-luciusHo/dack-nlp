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
    monkeypatch.setattr(rules, "PARAMS", {"min_count": 2, "lam": 1.5, "margin": 14.0})  # PARAMS thật là no-op (T-18); test cần bật sửa
    monkeypatch.setattr(rules, "_MODEL", rules.build(d, s, tmp_path / "c.pkl"))
