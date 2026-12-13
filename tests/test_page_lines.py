"""split_lines (cách cổ điển; paddle không có trong CI) trên ảnh trang nhỏ tự vẽ: mỗi "từ" là một khối mực, có dấu tách rời phía trên (như dấu tiếng Việt)."""
import random
from functools import partial

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.page import lines as L
from src.page.lines import find_lines, group_rows, split_lines

PAPER = (236, 228, 205)
split = partial(split_lines, method="classic")
find = partial(find_lines, method="classic")


def page(n=5, body=20, gap=14, heading=False, marks=True, seed=0, size=(640, None)):
    rng = random.Random(seed)
    heights = [round(body * 1.6) if heading and i == 0 else body for i in range(n)]
    w = size[0]
    h = size[1] or sum(heights) + gap * (n - 1) + 2 * 40 + body
    img = Image.new("RGB", (w, h), PAPER)
    d = ImageDraw.Draw(img)
    y, tops = 40, []
    for lh in heights:
        tops.append(y)
        x = 30 + rng.randint(0, 20)
        right = w - 30 - rng.randint(0, 200)
        while x < right:
            ww = rng.randint(lh, 3 * lh)
            d.rectangle((x, y + lh // 4, min(x + ww, right), y + lh), fill=(40, 35, 30))  # thân chữ
            if marks and rng.random() < 0.5:  # dấu thanh/mũ: mảnh nhỏ tách khỏi thân chữ
                mx = x + ww // 3
                d.rectangle((mx, y, mx + lh // 3, y + lh // 8), fill=(40, 35, 30))
            x += ww + rng.randint(lh // 3, lh // 2)
        y += lh + gap
    return img, tops


@pytest.mark.parametrize("seed", range(3))
def test_counts_lines_top_down(seed):
    img, tops = page(n=6, seed=seed)
    p = find(img)
    assert len(p.boxes) == 6
    assert [b[1] for b in p.boxes] == sorted(b[1] for b in p.boxes)
    for b, t in zip(p.boxes, tops):
        assert b[1] <= t + 6 and b[3] >= t + 20  # hộp phủ cả dấu phía trên lẫn thân chữ


def test_returns_images():
    img, _ = page(n=4)
    lines = split(img)
    assert len(lines) == 4 and all(isinstance(x, Image.Image) for x in lines)
    assert all(x.width > x.height for x in lines)


def test_tight_lines():
    img, _ = page(n=6, gap=3, seed=4)
    assert len(split(img)) == 6


def test_heading_not_split():
    img, _ = page(n=5, heading=True, seed=5)
    assert len(split(img)) == 5


def test_skewed_page():
    img, _ = page(n=6, seed=6)
    img = img.rotate(3, resample=Image.BICUBIC, expand=True, fillcolor=PAPER)
    p = find(img)
    assert len(p.boxes) == 6 and abs(p.angle + 3) <= 1.0


def test_uneven_light():
    img, _ = page(n=5, seed=7)
    a = np.asarray(img, dtype=np.float64) * np.linspace(1.0, 0.6, img.width)[None, :, None]
    assert len(split(Image.fromarray(a.astype(np.uint8)))) == 5


def test_blank_and_specks():
    img = Image.new("RGB", (400, 300), PAPER)
    assert split(img) == []
    ImageDraw.Draw(img).point([(50, 50), (200, 120), (300, 250)], fill=(0, 0, 0))
    assert split(img) == []


def test_accepts_path_and_array(tmp_path):
    img, _ = page(n=3)
    f = tmp_path / "p.png"
    img.save(f)
    assert len(split(f)) == len(split(str(f))) == len(split(np.asarray(img))) == 3


def test_read_page_fake_ocr(tiny):
    from src.page.read import FakeOCR, read_page

    img, _ = page(n=3)
    res = read_page(img, FakeOCR(), method="classic")
    assert len(res["lines"]) == 3 and res["split_s"] >= 0 and res["ocr_s"] >= 0
    assert res["raw"].splitlines() == [FakeOCR.TEXT.format(i=i) for i in (1, 2, 3)]
    assert res["text"].count("\n") == 2


def test_read_page_keeps_raw_and_corrected(tiny):
    from src.page.read import read_page

    class OCR:
        def predict(self, paths):
            return ["toi hoc" for _ in paths]

    res = read_page(page(n=2)[0], OCR(), method="classic")
    assert [ln["raw"] for ln in res["lines"]] == ["toi hoc"] * 2
    assert [ln["text"] for ln in res["lines"]] == ["tôi học"] * 2
    assert read_page(page(n=2)[0], OCR(), fix=False, method="classic")["text"] == "toi hoc\ntoi hoc"


def test_transparent_png():
    img, _ = page(n=3)
    a = np.asarray(img.convert("RGBA")).copy()
    a[..., 3] = np.where(a[..., 0] > 200, 0, 255)  # nền trong suốt, chữ đặc
    assert len(split(Image.fromarray(a, "RGBA"))) == 3


def test_group_rows_merges_same_row():
    def quad(x0, y0, x1, y1):
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)

    polys = [quad(300, 52, 500, 78), quad(10, 10, 200, 40), quad(10, 50, 250, 80), quad(220, 12, 400, 38)]
    assert group_rows(polys) == [(10, 10, 400, 40), (10, 50, 500, 80)]
    assert group_rows([]) == []


def test_auto_falls_back_to_classic(monkeypatch):
    monkeypatch.setattr(L, "paddle_available", lambda: False)
    img, _ = page(n=4)
    assert find_lines(img).boxes == find(img).boxes
    with pytest.raises(ValueError):
        find_lines(img, method="tesseract")


@pytest.mark.slow
def test_paddle_on_rendered_text():
    pytest.importorskip("paddleocr")
    from PIL import ImageFont

    font = ImageFont.load_default(size=28)
    img = Image.new("RGB", (900, 360), PAPER)
    d = ImageDraw.Draw(img)
    for i, t in enumerate(["The quick brown fox jumps", "over the lazy dog, again", "and again until the end", "of this small test page"]):
        d.text((40, 40 + i * 70), t, fill=(30, 30, 30), font=font)
    img = img.rotate(2, resample=Image.BICUBIC, fillcolor=PAPER)
    assert len(find_lines(img, "paddle").boxes) == 4
