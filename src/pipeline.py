"""OCR dòng chữ -> sửa dấu. python -m src.pipeline <ảnh dòng> [--ocr vietocr]

DEFAULT_OCR = VietOCR: CER val thấp nhất (0.0365 vs PaddleOCR 0.133), T-08. correct() trung tính với VietOCR (T-10).
"""
import argparse
import importlib

from src.correct.rules import correct

DEFAULT_OCR = "vietocr"


def run(path, model=None, ocr=DEFAULT_OCR):
    model = model or importlib.import_module(f"src.ocr.{ocr}").Model()
    return correct(model.predict([str(path)])[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--ocr", default=DEFAULT_OCR)
    a = ap.parse_args()
    print(run(a.image, ocr=a.ocr))


if __name__ == "__main__":
    main()
