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


def read_page(image, model, fix=True, method="auto"):
    """Ảnh trang -> dict(page, method, lines=[{box, raw, text}], raw, text, split_s, ocr_s).

    fix=False: bỏ bước sửa dấu (máy không có dữ liệu sửa lỗi), text = raw. method: cách tách dòng (xem find_lines).
    """
    if method == "auto":
        method = "paddle" if paddle_available() else "classic"
    t0 = time.perf_counter()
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
        "split_s": t1 - t0,
        "ocr_s": t2 - t1,
    }
