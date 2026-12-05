from src.correct import rules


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
