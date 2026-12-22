import numpy as np
import pytest

from src.ocr.paddleocr_ft_lists import make_lists
from src.ocr.paddleocr_ft_segment import split_line, word_gaps


def test_lists_only_split_ids(tmp_path):
    d = tmp_path / "data"
    (tmp_path / "splits").mkdir()
    d.mkdir()
    (d / "labels.txt").write_text("images/1.jpg\ta\nimages/2.jpg\tb\nimages/3.jpg\tc\n", encoding="utf-8")
    (d / "vi_dict.txt").write_text("a\nb\n", encoding="utf-8")
    (tmp_path / "splits/train.txt").write_text("images/1.jpg\nimages/2.jpg\n", encoding="utf-8")
    (tmp_path / "splits/val.txt").write_text("images/3.jpg\n", encoding="utf-8")
    make_lists(d, tmp_path / "splits", tmp_path / "out")
    assert (tmp_path / "out/train_list.txt").read_text(encoding="utf-8") == "images/1.jpg\ta\nimages/2.jpg\tb\n"
    assert (tmp_path / "out/val500_list.txt").read_text(encoding="utf-8") == "images/3.jpg\tc\n"


def _line(words, gap=20, w=60, h=20):
    img = np.full((h, 5), 255, "uint8")
    for _ in range(words):
        img = np.hstack([img, np.zeros((h, w), "uint8"), np.full((h, gap), 255, "uint8")])
    return img


def test_word_gaps_finds_inner_gaps_only():
    img = _line(3)
    assert len(word_gaps((255 - img).sum(0).astype("float32"), 20)) == 2


def test_split_line_needs_matching_gaps():
    pytest.importorskip("cv2")
    lab = " ".join(["x" * 13] * 4)  # 55 ký tự → 2 đoạn
    parts = split_line(_line(4), lab)
    assert [t for t, _ in parts] == [" ".join(["x" * 13] * 2)] * 2
    assert split_line(_line(3), lab) is None  # số khe != số khoảng trắng → bỏ dòng
