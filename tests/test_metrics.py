import unicodedata

import pytest

from src.eval.metrics import cer, edit_distance, exact_match, wer


def test_cer_hand_example():
    assert cer(["abc"], ["abd"]) == pytest.approx(1 / 3)


def test_cer_is_corpus_level():
    # (1 + 0) / (3 + 7), không phải trung bình (1/3 + 0)/2
    assert cer(["abc", "abcdefg"], ["abd", "abcdefg"]) == pytest.approx(0.1)


def test_perfect_and_empty():
    assert cer(["xin chào"], ["xin chào"]) == 0
    assert cer([], []) == 0
    assert cer([""], [""]) == 0
    assert cer(["abc"], [""]) == 1  # xóa hết
    assert cer(["ab"], ["abcd"]) == 1  # chèn thừa tính vào lỗi


def test_nfc_nfd_equal():
    s = "Việt Nam đẹp"
    d = unicodedata.normalize("NFD", s)
    assert d != s
    assert cer([s], [d]) == 0 and wer([s], [d]) == 0 and exact_match([s], [d]) == 1


def test_case_and_punct_matter():
    assert cer(["Abc."], ["abc"]) == pytest.approx(2 / 4)


def test_wer():
    assert wer(["a b c d"], ["a x c d"]) == pytest.approx(1 / 4)


def test_exact():
    assert exact_match(["a", "b"], ["a", "c"]) == 0.5


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3


def test_length_mismatch():
    with pytest.raises(AssertionError):
        cer(["a"], [])
