from PIL import Image

from src.page import read
from src.page.lines import Page


class _M:
    def predict(self, paths):
        return ["x"] * len(paths)


def _setup(monkeypatch):
    monkeypatch.setattr(read, "find_lines", lambda img, m: Page(img, [(0, 0, 100, 10)], 0.0))


def test_auto_rotate_picks_best_angle(monkeypatch):
    _setup(monkeypatch)
    scores = iter([0.1, 0.9])  # góc 0 xấu, góc 90 tốt (>= good) nên dừng
    assert read.auto_rotate(Image.new("RGB", (120, 40)), _M(), score=lambda t: next(scores)) == 90


def test_auto_rotate_keeps_zero_when_good(monkeypatch):
    _setup(monkeypatch)
    assert read.auto_rotate(Image.new("RGB", (120, 40)), _M(), score=lambda t: 0.95) == 0
