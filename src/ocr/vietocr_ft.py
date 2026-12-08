"""VietOCR vgg_transformer đã fine-tune (T-16): vocab mở rộng + ảnh rộng tới 1024. Chạy trong envs/vietocr.

Trọng số không nằm trong git: tạo lại bằng src/ocr/vietocr_train.py (README), đặt ở VIETOCR_FT_WEIGHTS
(mặc định work/vietocr_ft/best.pth).
"""
import hashlib
import os
from pathlib import Path

import torch
from PIL import Image
from vietocr.tool.predictor import Predictor

from src.ocr.vietocr import CFG_DIR, Cfg
from src.ocr.vietocr_train import EXTRA


class Model:
    def __init__(self, weights=None):
        w = Path(weights or os.environ.get("VIETOCR_FT_WEIGHTS", "work/vietocr_ft/best.pth"))
        if not w.is_file():
            raise FileNotFoundError(f"thiếu {w}: xem README để tạo lại trọng số fine-tune")
        cfg = Cfg.load_config_from_file(CFG_DIR / "base.yml")
        cfg.update(Cfg.load_config_from_file(CFG_DIR / "vgg-transformer.yml"))
        cfg["vocab"] += EXTRA
        cfg["dataset"]["image_max_width"] = 1024
        cfg["weights"] = str(w)
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        cfg["predictor"]["beamsearch"] = False
        self._p = Predictor(cfg)
        self.weights = f"vgg_transformer-ft:{hashlib.sha256(w.read_bytes()).hexdigest()}"

    def predict(self, paths):
        return self._p.predict_batch([Image.open(p).convert("RGB") for p in paths])
