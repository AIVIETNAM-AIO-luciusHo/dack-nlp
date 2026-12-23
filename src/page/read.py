"""Đọc cả trang: split_lines -> OCR từng dòng qua src.pipeline.run -> văn bản trước và sau sửa dấu."""
import tempfile
import time
from pathlib import Path

from src import pipeline
from src.page.lines import find_lines, paddle_available


class _Recorder:
    """Bọc mô hình OCR để giữ lại văn bản thô (trước sửa dấu) mà pipeline.run trả qua correct()."""

    def __init__(self, model):
        self.model, self.raw = model, []

    def predict(self, paths):
        out = self.model.predict(paths)
        self.raw += out
        return out


class FakeOCR:
    """OCR giả cho demo khi chưa có mô hình thật: trả văn bản cố định, cài sẵn lỗi dấu kiểu OCR
    ("Ngưòi", "đoc") để thấy bước sửa dấu khi bật tham số sửa mạnh."""

    TEXT = "Dòng {i} (OCR giả): Ngưòi xưa nói đoc sách phải hiểu nghĩa"

    def __init__(self):
        self.i = 0

    def predict(self, paths):
        out = []
        for _ in paths:
            self.i += 1
            out.append(self.TEXT.format(i=self.i))
        return out


def _vocab_score(texts):
    """Tỉ lệ âm tiết có trong từ điển tiếng Việt (tần suất >= 2): văn bản đúng chiều cho điểm cao."""
    from src.correct import rules

    uni = rules._model()["uni"]
    toks = [w for t in texts for w in rules.tokens(t)]
    return sum(uni.get(w, 0) >= 2 for w in toks) / len(toks) if len(toks) >= 5 else 0.0


def auto_rotate(image, model, method="auto", score=_vocab_score, sample=6, good=0.85):
    """Chọn góc xoay (0/90/180/270 độ, ngược chiều kim đồng hồ) để chữ nằm ngang và đúng chiều.

    Với mỗi góc: tách dòng, OCR vài dòng dài nhất rồi chấm điểm từ vựng; dừng sớm khi điểm >= good.
    Cần dữ liệu từ điển (rules._model); không có thì ném lỗi để người gọi chọn góc tay.
    """
    best_score, best_rot = -1.0, 0
    for rot in (0, 90, 270, 180):
        img = image.rotate(rot, expand=True) if rot else image
        boxes = [b for b in find_lines(img, method).boxes if b[2] - b[0] > 4 * (b[3] - b[1])]  # dòng chữ nằm ngang
        boxes = sorted(boxes, key=lambda b: b[0] - b[2])[:sample]
        if not boxes:
            continue
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, box in enumerate(boxes):
                path = Path(d) / f"r{i}.png"
                img.crop(box).save(path)
                paths.append(str(path))
            s = score(model.predict(paths))
        if s > best_score:
            best_score, best_rot = s, rot
        if s >= good:
            break
    return best_rot


def read_page(image, model, fix=True, method="auto", rotate=0):
    """Ảnh trang -> dict(page, method, lines=[{box, raw, text}], raw, text, split_s, ocr_s, rotation).

    fix=False: bỏ bước sửa dấu (máy không có dữ liệu sửa lỗi), text = raw. method: cách tách dòng (xem find_lines).
    rotate: góc xoay trước khi tách dòng (0/90/180/270, ngược chiều kim đồng hồ) hoặc "auto" (xem auto_rotate).
    """
    if method == "auto":
        method = "paddle" if paddle_available() else "classic"
    t0 = time.perf_counter()
    if rotate == "auto":
        rotate = auto_rotate(image, model, method)
    if rotate:
        image = image.rotate(rotate, expand=True)
    page = find_lines(image, method)
    t1 = time.perf_counter()
    lines = []
    with tempfile.TemporaryDirectory() as d:
        for i, box in enumerate(page.boxes):
            path = Path(d) / f"line{i:03d}.png"
            page.image.crop(box).save(path)
            if fix:
                rec = _Recorder(model)
                text = pipeline.run(path, model=rec)
                raw = rec.raw[0]
            else:
                raw = text = model.predict([str(path)])[0]
            lines.append({"box": box, "raw": raw, "text": text})
    t2 = time.perf_counter()
    return {
        "page": page,
        "method": method,
        "lines": lines,
        "raw": "\n".join(x["raw"] for x in lines),
        "text": "\n".join(x["text"] for x in lines),
        "rotation": rotate,
        "split_s": t1 - t0,
        "ocr_s": t2 - t1,
    }
