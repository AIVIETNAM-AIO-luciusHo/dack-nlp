"""T-13: tái chạy ngẫu nhiên N mẫu của một run và đối chiếu từng dự đoán với predictions.csv.

python -m benchmark.recheck --model vietocr --run results/<test run> [--n 50] [--correct]
--correct: đối chiếu dòng "OCR + luật" (đầu ra = correct(dự đoán mới) so với correct(dự đoán đã lưu)).
Chạy trong env của mô hình. Seed cố định để tái lập lựa chọn mẫu.
"""
import argparse
import importlib
import random
from pathlib import Path

from benchmark.mvp_table import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--correct", action="store_true")
    ap.add_argument("--data", default="my-docs/data/data")
    a = ap.parse_args()
    _, paths, _, saved = load(a.run, a.split)
    idx = random.Random(a.seed).sample(range(len(paths)), a.n)
    model = importlib.import_module(f"src.ocr.{a.model}").Model()
    new = model.predict([str(Path(a.data) / paths[i]) for i in idx])
    if a.correct:
        from src.correct.rules import correct
        new, saved = [correct(x) for x in new], [correct(s) for s in saved]
        bad = [(paths[i], saved[i], n) for i, n in zip(idx, new) if saved[i] != n]
    else:
        bad = [(paths[i], saved[i], n) for i, n in zip(idx, new) if saved[i] != n]
    print(f"{a.model}{' +luật' if a.correct else ''}: {a.n - len(bad)}/{a.n} khớp")
    for b in bad:
        print("  KHÁC", *b, sep="\n    ")


if __name__ == "__main__":
    main()
