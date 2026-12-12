"""So sánh cách tách dòng trên ảnh trang ghép từ ảnh dòng (T-33, issue #34). Ảnh/kết quả ở work/, không commit.

Dựng trang (chỉ lấy ảnh dòng của val, không đụng test):
    python -m benchmark.page_lines make --n 12 --out work/pages
Đo (classic chạy ở .venv; paddle chạy trong envs/paddle):
    python -m benchmark.page_lines eval --pages work/pages --method classic
    PYTHONPATH=. envs/paddle/bin/python -m benchmark.page_lines eval --pages work/pages --method paddle
    (PADDLE_DET=PP-OCRv5_mobile_det để đổi bộ phát hiện; mặc định PP-OCRv5_server_det)
Ảnh trang thật (không có đáp án): eval --pages <thư mục ảnh> --method ... --save <thư mục> để xem hộp dòng bằng mắt.

Kiểu trang (mỗi trang 8-18 dòng lấy ngẫu nhiên từ val, đưa về cùng cỡ chữ 24/32/44 px và cùng màu giấy):
  clean   khoảng cách dòng 6-20 px, dòng đầu là tiêu đề cỡ chữ 1,6 lần
  tight   khoảng cách 0-3 px (dòng gần chạm nhau)
  skew    như clean, xoay +-2..4 độ
  photo   phóng 1,6 lần, xoay +-1..2 độ, ánh sáng lệch một phía, nhiễu, mờ nhẹ (giả ảnh điện thoại)
Đúng = hộp dự đoán chứa tâm đúng một dòng đáp án (so trong khung ảnh đầu vào). thiếu/thừa đếm theo đó.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DATA = Path("my-docs/data/data")
KINDS = ("clean", "tight", "skew", "photo")


def _rot(pt, angle, size):
    """Tọa độ điểm sau Image.rotate(angle) quanh tâm ảnh (expand=False)."""
    cx, cy = size[0] / 2, size[1] / 2
    a = math.radians(angle)
    x, y = pt[0] - cx, pt[1] - cy
    return (cx + x * math.cos(a) + y * math.sin(a), cy - x * math.sin(a) + y * math.cos(a))


def ink_height(im):
    """Chiều cao vùng chữ (px) của một ảnh dòng: hàng có đủ điểm tối."""
    g = np.asarray(im.convert("L"), dtype=np.float64)
    prof = (g < np.median(g) - 40).sum(1)
    rows = np.flatnonzero(prof > 0.1 * prof.max()) if prof.max() else []
    return (rows[-1] - rows[0] + 1) if len(rows) else im.height


def normalize(im, body, bg):
    """Đưa dòng về cùng cỡ chữ (chiều cao chữ = body px) và cùng màu giấy bg: như một trang của cùng một cuốn sách."""
    im = im.convert("RGB")
    s = body / ink_height(im)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BICUBIC)
    a = np.asarray(im, dtype=np.float64)
    paper = np.percentile(a.reshape(-1, 3), 90, axis=0)
    return Image.fromarray((a / paper * np.asarray(bg)).clip(0, 255).astype(np.uint8))


def compose(lines, kind, rng):
    gaps = (0, 3) if kind == "tight" else (6, 20)
    margin = 60
    bg = (rng.randint(225, 245), rng.randint(215, 235), rng.randint(190, 215))  # giấy ngả vàng
    body = rng.choice((24, 32, 44))
    lines = [normalize(im, body * (1.6 if i == 0 and kind == "clean" else 1.0), bg) for i, im in enumerate(lines)]
    w = max(im.width for im in lines) + 2 * margin
    ys, y = [], margin
    for im in lines:
        ys.append(y)
        y += im.height + rng.randint(*gaps)
    h = y + margin
    page = Image.new("RGB", (w, h), bg)
    centers = []
    for im, y0 in zip(lines, ys):
        page.paste(im.convert("RGB"), (margin, y0))
        centers.append((margin + im.width / 2, y0 + im.height / 2, im.height))
    angle = 0.0
    if kind in ("skew", "photo"):
        s = 1.6 if kind == "photo" else 1.0
        if s != 1.0:
            page = page.resize((round(w * s), round(h * s)), Image.BICUBIC)
            centers = [(x * s, y * s, hh * s) for x, y, hh in centers]
        lo, hi = (2, 4) if kind == "skew" else (1, 2)
        angle = rng.uniform(lo, hi) * rng.choice((-1, 1))
        page = page.rotate(angle, resample=Image.BICUBIC, fillcolor=bg)
        centers = [(*_rot((x, y), angle, page.size), hh) for x, y, hh in centers]
    if kind == "photo":
        a = np.asarray(page, dtype=np.float64)
        grad = np.linspace(1.0, 0.55, a.shape[1])[None, :, None]  # tối dần sang phải
        a = a * grad + np.random.default_rng(rng.randint(0, 10**6)).normal(0, 8, a.shape)
        page = Image.fromarray(a.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))
    return page, centers, angle


def make(args):
    rng = random.Random(args.seed)
    val = [p for p in (Path("splits") / "val.txt").read_text(encoding="utf-8").split()]
    rng.shuffle(val)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    k = 0
    for i in range(args.n):
        kind = KINDS[i % len(KINDS)]
        n = rng.randint(8, 18)
        lines = [Image.open(DATA / p) for p in val[k : k + n]]
        k += n
        page, centers, angle = compose(lines, kind, rng)
        name = f"page{i:02d}_{kind}"
        page.save(out / f"{name}.jpg", quality=92)
        (out / f"{name}.json").write_text(json.dumps({"kind": kind, "angle": angle, "lines": centers}), encoding="utf-8")
    print(f"{args.n} trang -> {out}")


def classic(path):
    from src.page.lines import find_lines

    p = find_lines(path)
    # hộp nằm trong khung đã chỉnh nghiêng; đưa tâm hộp về khung ảnh đầu vào để so với đáp án
    return [(*_rot(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), -p.angle, p.image.size), b) for b in p.boxes], p.image


_DET = None


def paddle(path, model=None):
    """Bộ phát hiện chữ PaddleOCR -> đa giác từng cụm chữ -> gom theo hàng thành dòng."""
    global _DET
    import os

    from paddleocr import TextDetection

    model = model or os.environ.get("PADDLE_DET", "PP-OCRv5_server_det")
    # enable_mkldnn=False: oneDNN của paddle 3.3 trên CPU Windows lỗi ConvertPirAttribute2RuntimeAttribute
    _DET = _DET or TextDetection(model_name=model, enable_mkldnn=False)
    polys = [np.asarray(p) for p in next(iter(_DET.predict(str(path))))["dt_polys"]]
    boxes = sorted((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()) for p in polys)
    boxes.sort(key=lambda b: (b[1] + b[3]) / 2)
    rows = []
    for b in boxes:
        for r in rows:
            ov = min(r[3], b[3]) - max(r[1], b[1])
            if ov > 0.5 * min(r[3] - r[1], b[3] - b[1]):
                r[:] = [min(r[0], b[0]), min(r[1], b[1]), max(r[2], b[2]), max(r[3], b[3])]
                break
        else:
            rows.append(list(b))
    rows.sort(key=lambda r: r[1])
    img = Image.open(path).convert("RGB")
    return [((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, tuple(int(v) for v in r)) for r in rows], img


def score(pred, gt):
    """Ghép tham lam: mỗi dòng đáp án khớp tối đa một hộp có tâm cách < nửa chiều cao dòng."""
    used, ok = set(), 0
    for x, y, h in gt:
        for j, (px, py, _) in enumerate(pred):
            if j not in used and abs(py - y) < 0.5 * h:
                used.add(j)
                ok += 1
                break
    return ok, len(gt) - ok, len(pred) - ok


def evaluate(args):
    fn = {"classic": classic, "paddle": paddle}[args.method]
    save = Path(args.save) if args.save else None
    if save:
        save.mkdir(parents=True, exist_ok=True)
    rows = []
    for img in sorted(p for p in Path(args.pages).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
        t = time.perf_counter()
        pred, frame = fn(img)
        dt = time.perf_counter() - t
        g = img.with_suffix(".json")
        if g.exists():
            gt = json.loads(g.read_text(encoding="utf-8"))["lines"]
            ok, miss, extra = score(pred, gt)
            rows.append((img.stem, len(gt), len(pred), ok, miss, extra, dt))
        else:
            rows.append((img.stem, None, len(pred), None, None, None, dt))
        if save:
            d = ImageDraw.Draw(frame)
            for _, _, b in pred:
                d.rectangle(b, outline=(255, 0, 0), width=3)
            frame.save(save / f"{img.stem}_{args.method}.jpg")
    print(f"| trang | dòng thật | dự đoán | đúng | thiếu | thừa | giây |  ({args.method})\n|---|---|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join("-" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
    lab = [r for r in rows if r[1] is not None]
    if lab:
        tot = [sum(r[i] for r in lab) for i in (1, 3, 4, 5)]
        exact = sum(r[4] == 0 and r[5] == 0 for r in lab)
        print(f"\nTổng: {tot[0]} dòng, đúng {tot[1]}, thiếu {tot[2]}, thừa {tot[3]}; trang đúng hoàn toàn {exact}/{len(lab)}; "
              f"trung bình {sum(r[6] for r in rows) / len(rows):.2f} s/trang")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--n", type=int, default=12)
    m.add_argument("--out", default="work/pages")
    m.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--pages", default="work/pages")
    e.add_argument("--method", choices=("classic", "paddle"), default="classic")
    e.add_argument("--save", help="thư mục lưu ảnh vẽ hộp dòng")
    a = ap.parse_args()
    make(a) if a.cmd == "make" else evaluate(a)


if __name__ == "__main__":
    main()
