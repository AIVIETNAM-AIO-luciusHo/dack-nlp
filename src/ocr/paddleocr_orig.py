"""PaddleOCR gốc (chưa fine-tune), chỉ nhận dạng (ảnh đã là một dòng chữ). Chạy trong envs/paddle.

Chọn mô hình: PADDLE_REC=<tên> (mặc định MODEL_NAME, chốt bằng CER trên 200 ảnh train).
"""
import hashlib
import os
from pathlib import Path

import paddleocr
from paddleocr import TextRecognition

MODEL_NAME = "PP-OCRv6_medium_rec"
BATCH = 16


class Model:
    def __init__(self, name=None):
        self.name = name or os.environ.get("PADDLE_REC", MODEL_NAME)
        self._m = TextRecognition(model_name=self.name)
        self.weights = f"{self.name}@paddleocr-{paddleocr.__version__}:{self._hash()}"

    def _hash(self):
        f = Path.home() / ".paddlex/official_models" / self.name / "inference.pdiparams"  # nơi paddlex tải trọng số
        return hashlib.sha256(f.read_bytes()).hexdigest()[:16] if f.is_file() else "unknown"

    def predict(self, paths):
        out = []
        for r in self._m.predict([str(p) for p in paths], batch_size=BATCH):
            out.append(r["rec_text"])
        if len(out) != len(paths):
            raise RuntimeError(f"Paddle trả {len(out)} kết quả cho {len(paths)} ảnh")
        return out
