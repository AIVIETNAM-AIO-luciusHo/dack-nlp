"""PaddleOCR PP-OCRv6 small rec đã fine-tune trên vi_dict.txt (T-15), chỉ nhận dạng. Chạy trong envs/paddle.

Trọng số suy luận không nằm trong git: tạo lại bằng README (mục "Fine-tune PaddleOCR"), đặt ở PADDLE_FT_DIR
(mặc định work/ft/infer).
"""
import hashlib
import os
from pathlib import Path

from paddleocr import TextRecognition

NAME = os.environ.get("PADDLE_FT_NAME", "PP-OCRv6_small_rec")
BATCH = 16


class Model:
    def __init__(self, model_dir=None):
        d = Path(model_dir or os.environ.get("PADDLE_FT_DIR", "work/ft/infer"))
        f = d / "inference.pdiparams"
        if not f.is_file():
            raise FileNotFoundError(f"thiếu {f}: xem README để tạo lại trọng số fine-tune")
        self._m = TextRecognition(model_name=NAME, model_dir=str(d))
        self.weights = f"{NAME}-ft:{hashlib.sha256(f.read_bytes()).hexdigest()}"

    def predict(self, paths):
        out = [r["rec_text"] for r in self._m.predict([str(p) for p in paths], batch_size=BATCH)]
        if len(out) != len(paths):
            raise RuntimeError(f"Paddle trả {len(out)} kết quả cho {len(paths)} ảnh")
        return out
