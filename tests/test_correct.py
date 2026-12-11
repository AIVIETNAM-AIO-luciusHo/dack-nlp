"""T-11: correct() không được làm hỏng văn bản đã đúng (phần không cần OCR thật)."""
import unicodedata

from src.correct import rules

REAL_PARAMS = dict(rules.PARAMS)  # trước khi fixture `tiny` thay bằng tham số bật sửa

CLEAN = ["tôi đi học", "ngoại tuổi", "Tôi ĐI học.", "tôi, đi (học) 1930 !", "  tôi   đi\thọc  ", "xyz qwe"]
BROKEN = ["toi di hoc", "NGOAI tuoi", "Toi hoc, ngoai.", "toi   ngoai 12"]


def test_clean_text_unchanged(tiny):
    for t in CLEAN:
        assert rules.correct(t) == t


def test_idempotent(tiny):
    for t in CLEAN + BROKEN:
        once = rules.correct(t)
        assert rules.correct(once) == once


def test_output_nfc(tiny):
    nfd = unicodedata.normalize("NFD", "tôi đi học")
    out = rules.correct(nfd)
    assert out == unicodedata.normalize("NFC", out) == "tôi đi học"
    assert unicodedata.is_normalized("NFC", rules.correct("toi ngoai"))


def test_spacing_and_punct_kept(tiny):
    assert rules.correct("toi   ngoai, 12!") == "tôi   ngoại, 12!"


def test_unknown_word_untouched(tiny):
    assert rules.correct("xyz") == "xyz"


def test_params_override(tiny):
    # min_count cao: "tuổi"(400) coi là lạ nhưng vẫn là ứng viên tốt nhất -> không đổi
    assert rules.correct("tuổi", {"min_count": 10_000}) == "tuổi"


def test_default_params_are_noop(tiny, monkeypatch):
    monkeypatch.setattr(rules, "PARAMS", REAL_PARAMS)  # PARAMS thật (T-18) không được đổi văn bản
    assert rules.correct("toi hoc nghiã") == "toi hoc nghiã"
