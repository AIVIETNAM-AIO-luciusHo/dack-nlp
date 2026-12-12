"""Tách ảnh trang thành ảnh dòng (cách cổ điển: nhị phân hóa + chiếu ngang). Chỉ cần numpy + Pillow.

Các bước (xem docs/research/page-lines.md):
1. Thu nhỏ ảnh để phân tích (cạnh dài <= MAX_SIDE), nhị phân hóa ngưỡng cục bộ kiểu Bradley
   (điểm tối hơn trung bình cửa sổ quanh nó THRESH lần) -> chịu được ánh sáng không đều khi chụp điện thoại.
2. Chỉnh nghiêng: thử góc trong [-MAX_SKEW, MAX_SKEW], chọn góc làm hồ sơ chiếu ngang "nhọn" nhất.
3. Ước lượng chiều cao dòng, xóa vệt mực liền quá dài: dọc > 2,5 dòng (mép trang, bóng gáy sách),
   ngang > max(10 dòng, 30% bề rộng) (viền trang, đường kẻ).
4. Chiếu ngang: hàng có mực > ngưỡng là hàng chữ; các đoạn hàng chữ liền nhau là ứng viên dòng.
5. Gộp đoạn thấp sát dòng kề (dấu thanh/mũ tách khỏi thân chữ, tầng dấu của tiêu đề) vào dòng đó;
   tách đoạn cao bất thường (hai dòng dính nhau) tại cực tiểu rõ của hồ sơ chiếu.
6. Mỗi dòng cắt theo bề rộng có mực (bỏ đốm nhiễu), thêm lề, trả về theo thứ tự từ trên xuống.
"""
import itertools
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 1600  # cạnh dài tối đa của ảnh phân tích
THRESH = 0.15  # Bradley: mực nếu xám < trung bình cửa sổ * (1 - THRESH)
MAX_SKEW = 5.0  # độ
SKEW_STEP = 0.5
SMALL = 0.45  # đoạn thấp hơn SMALL * chiều cao dòng trung vị: dấu/nhiễu, không phải dòng riêng
TALL = 1.6  # đoạn cao hơn TALL * trung vị: nhiều dòng dính nhau
VALLEY = 0.35  # cực tiểu phải thấp hơn VALLEY * trung bình đoạn mới coi là ranh giới hai dòng
PAD = 0.15  # lề quanh dòng, theo tỉ lệ chiều cao dòng


def _load(image):
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image = ImageOps.exif_transpose(image)  # ảnh điện thoại lưu hướng xoay trong EXIF
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")  # nền trong suốt -> trắng (convert("RGB") sẽ cho nền đen)
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(bg, rgba)
    return image.convert("RGB")


def _box_mean(a, r):
    """Trung bình trong cửa sổ (2r+1)^2 bằng ảnh tích phân, biên lặp lại."""
    p = np.pad(a, r + 1, mode="edge").astype(np.float64)
    s = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    tot = s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]
    return (tot / (k * k))[: a.shape[0], : a.shape[1]]


def binarize(gray):
    """Mặt nạ mực (True = chữ) từ ảnh xám float."""
    r = max(7, min(gray.shape) // 16)
    ink = gray < _box_mean(gray, r) * (1 - THRESH)
    return ink & (gray < np.percentile(gray, 98) - 20)  # bỏ vùng phẳng sáng (nền) dù hơi gợn


def _sharpness(mask):
    prof = mask.sum(1).astype(np.float64)
    return float(np.square(np.diff(prof)).sum())


def estimate_skew(mask):
    """Góc (độ, ngược chiều kim đồng hồ) cần xoay ảnh để dòng chữ nằm ngang."""
    small = Image.fromarray(mask.astype(np.uint8) * 255)
    if small.width > 800:
        small = small.resize((800, max(1, round(small.height * 800 / small.width))), Image.BILINEAR)
    best, best_s = 0.0, -1.0
    for a in np.arange(-MAX_SKEW, MAX_SKEW + 1e-9, SKEW_STEP):
        s = _sharpness(np.asarray(small.rotate(a, resample=Image.BILINEAR)) > 127)
        if s > best_s + 1e-9 or (abs(s - best_s) <= 1e-9 and abs(a) < abs(best)):
            best, best_s = float(a), s
    return best


def _runs(on):
    """Các đoạn [a, b) liên tiếp True."""
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _split_tall(prof, a, b, h):
    """Tách đoạn cao bất thường tại cực tiểu rõ của hồ sơ chiếu.

    Không có cực tiểu rõ, hoặc cắt ra lát mỏng hơn 0,6 dòng (tầng dấu của tiêu đề cỡ lớn), thì giữ nguyên.
    """
    n = round((b - a) / h)
    if n < 2:
        return [(a, b)]
    cuts = [a]
    for i in range(1, n):
        c = a + round(i * (b - a) / n)
        lo, hi = max(cuts[-1] + 1, c - int(h / 2)), min(b - 1, c + int(h / 2))
        if hi <= lo:
            continue
        m = lo + int(np.argmin(prof[lo:hi]))
        if prof[m] < VALLEY * prof[a:b].mean() and min(m - cuts[-1], b - m) >= 0.6 * h:  # không cắt ra lát mỏng
            cuts.append(m)
    cuts.append(b)
    return list(itertools.pairwise(cuts))


def _rows(mask):
    """Khoảng hàng [top, bottom) của từng dòng trên mặt nạ."""
    prof = mask.sum(1).astype(np.float64)
    if prof.max() == 0:
        return [], 0.0
    prof_s = np.convolve(prof, np.ones(3) / 3, mode="same")
    thr = max(1.0, 0.05 * np.percentile(prof_s[prof_s > 0], 90))
    runs = _runs(prof_s > thr)
    if not runs:
        return [], 0.0
    h = float(np.median([b - a for a, b in runs if b - a > 2] or [b - a for a, b in runs]))
    big = [r for r in runs if r[1] - r[0] >= SMALL * h]
    if big:
        h = float(np.median([b - a for a, b in big]))
    # dòng chữ mờ có thể vỡ thành nhiều đoạn thấp sát nhau: gộp lại trước khi xét
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= 0.5 * h and max(b - a, merged[-1][1] - merged[-1][0]) < SMALL * h \
                and b - merged[-1][0] <= 1.2 * h:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    runs = [tuple(r) for r in merged]
    # đoạn thấp sát một dòng (dấu thanh/mũ tách khỏi thân chữ, kể cả tầng dấu của tiêu đề cỡ lớn) thì gộp vào
    # dòng kề, so với chiều cao của chính dòng kề đó; đứng riêng thì giữ (chú thích cỡ nhỏ), đốm nhiễu lọc ở find_lines
    lines = [list(r) for r in runs]
    while True:
        best = None
        for i, (a, b) in enumerate(lines):
            for j in (i - 1, i + 1):
                if not 0 <= j < len(lines):
                    continue
                na, nb = lines[j]
                gap = max(na - b, a - nb, 0)
                attach = b - a < SMALL * max(h, nb - na) and b - a < nb - na and gap <= 0.5 * min(h, nb - na)
                if attach and (best is None or b - a < best[0]):
                    best = (b - a, i, j)
        if best is None:
            break
        _, i, j = best
        lines[j] = [min(lines[i][0], lines[j][0]), max(lines[i][1], lines[j][1])]
        del lines[i]
    out = []
    for a, b in sorted(lines):
        out += _split_tall(prof_s, a, b, h) if b - a > TALL * h else [(a, b)]
    return out, h


def _drop_long_runs(mask, max_len, axis):
    """Xóa các vệt mực liền dài hơn max_len theo trục (0: dọc, 1: ngang): mép trang, bóng gáy sách, đường kẻ."""
    m = mask if axis == 0 else mask.T
    out = m.copy()
    pad = np.zeros((1, m.shape[1]), dtype=np.int8)
    d = np.diff(np.concatenate([pad, m.astype(np.int8), pad]), axis=0)
    for c in np.flatnonzero(m.sum(0) > max_len):
        starts, ends = np.flatnonzero(d[:, c] == 1), np.flatnonzero(d[:, c] == -1)
        for a, b in zip(starts, ends):
            if b - a > max_len:
                out[a:b, c] = False
    return out if axis == 0 else out.T


def _span(band, lh):
    """Khoảng cột [x0, x1) có chữ trong dải một dòng cao lh, hoặc None nếu chỉ là nhiễu.

    Gom cột chữ thành cụm cách nhau < 1,5 lh, bỏ cụm quá ít mực (đốm, bụi) rồi lấy từ cụm đầu đến cụm cuối.
    """
    col = band.sum(0)
    xs = np.flatnonzero(col > 0)
    if xs.size == 0:
        return None
    groups, start = [], xs[0]
    for p, q in itertools.pairwise(xs):
        if q - p > 1.5 * lh:
            groups.append((start, p + 1))
            start = q
    groups.append((start, xs[-1] + 1))
    keep = [(x0, x1) for x0, x1 in groups if col[x0:x1].sum() >= 0.3 * lh * lh]
    if not keep:
        return None
    return keep[0][0], keep[-1][1]


class Page(NamedTuple):
    image: Image.Image  # ảnh gốc đã xoay chỉnh nghiêng (cùng kích thước ảnh gốc)
    boxes: list  # [(left, top, right, bottom)] theo tọa độ `image`, từ trên xuống
    angle: float  # góc đã xoay (độ, ngược chiều kim đồng hồ)


def find_lines(image):
    """Ảnh trang -> Page(ảnh đã chỉnh nghiêng, hộp từng dòng, góc xoay)."""
    img = _load(image)
    scale = min(1.0, MAX_SIDE / max(img.size))
    small = img if scale == 1.0 else img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
    gray = np.asarray(small.convert("L"), dtype=np.float64)
    angle = estimate_skew(binarize(gray))
    if angle:
        bg = tuple(int(np.median(np.asarray(img)[..., c])) for c in range(3))
        img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=bg)
        small = small.rotate(angle, resample=Image.BICUBIC, fillcolor=bg)
        gray = np.asarray(small.convert("L"), dtype=np.float64)
    mask = binarize(gray)
    _, h = _rows(mask)
    if h:
        mask = _drop_long_runs(mask, 2.5 * h, 0)
        mask = _drop_long_runs(mask, max(10 * h, 0.3 * mask.shape[1]), 1)
    rows, h = _rows(mask)
    boxes = []
    for a, b in rows:
        span = _span(mask[a:b], b - a)
        if span is None:
            continue
        pad = PAD * max(b - a, SMALL * h)
        box = (span[0] - pad, a - pad, span[1] + pad, b + pad)
        x0, y0, x1, y1 = (round(v / scale) for v in box)
        boxes.append((max(0, x0), max(0, y0), min(img.width, x1), min(img.height, y1)))
    return Page(img, boxes, angle)


def split_lines(image):
    """Ảnh trang (đường dẫn, PIL.Image hoặc mảng numpy) -> list[PIL.Image] ảnh dòng, từ trên xuống."""
    page = find_lines(image)
    return [page.image.crop(b) for b in page.boxes]
