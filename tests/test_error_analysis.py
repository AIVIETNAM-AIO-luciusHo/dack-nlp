import pytest

from benchmark.error_analysis import BINS, analyze, edits
from src.eval.metrics import edit_distance, norm


@pytest.mark.parametrize(("a", "b", "kind"), [
    ("ủ", "ú", "tone"), ("ắ", "á", "shape"), ("đ", "d", "shape"),
    ("Ờ", "ờ", "case"), ("a.", "a,", "symbol"), ("ab", "a", "missing"),
    ("a", "ab", "extra"), ("a", "z", "other"), ("ắ", "à", "other"),
])
def test_single_edit(a, b, kind):
    assert edits(a, b) == {kind: 1}


def test_alignment():
    for a, b in [("a\u0301", "á"), ("abc", ""), ("", "a?"), ("ab", "ba"), ("ỏm", "Ọmmm")]:
        assert sum(edits(a, b).values()) == edit_distance(norm(a), norm(b))


def test_length_bins(tmp_path):
    path = tmp_path / "p.csv"
    lines = [f"{n},{'a' * n},{'a' * (n - 1)}" for n in (20, 21, 40, 41, 60, 61)]
    path.write_text("path,label,prediction\n" + "\n".join(lines), encoding="utf-8")
    groups, _ = analyze(path)
    assert [groups[b]["missing"] for b in BINS] == [1, 2, 2, 1]
