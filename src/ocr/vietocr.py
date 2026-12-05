"""VietOCR (vgg_transformer, trọng số tiền huấn luyện tự tải). Chạy trong envs/vietocr."""
import hashlib
from importlib.metadata import version
from pathlib import Path

import torch
from PIL import Image
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor
from vietocr.tool.utils import download_weights

CONFIG = "vgg_transformer"


class Model:
    def __init__(self):
        cfg = Cfg.load_config_from_name(CONFIG)
        cfg["weights"] = w = download_weights(cfg["weights"])  # URL -> file cục bộ (/tmp, có cache) để băm
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        cfg["predictor"]["beamsearch"] = False
        self._p = Predictor(cfg)
        h = hashlib.sha256(Path(w).read_bytes()).hexdigest()[:16]
        self.weights = f"{CONFIG}@vietocr-{version('vietocr')}:{h}"

    def predict(self, paths):
        # ảnh lỗi: Image.open ném lỗi, harness sẽ đếm vào `failed`
        imgs = [Image.open(p).convert("RGB") for p in paths]
        return self._p.predict_batch(imgs)

