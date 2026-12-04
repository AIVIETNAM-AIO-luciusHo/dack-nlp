"""Đo bộ sửa lỗi trên dự đoán OCR của tập VAL (T-10, T-11).

python -m benchmark.correct_report results/<run-id> [--tune] [--examples 30]
Từ chối chạy nếu run không phải val: test không được dùng để chỉnh hay chọn.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

from src.correct import rules
from src.eval.metrics import cer, norm


def load(run):
    run = Path(run)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    if meta["split"] != "val":
        raise SystemExit(f"chỉ dùng run val, nhận được split={meta['split']}")
    with open(run / "predictions.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["label"] for r in rows], [r["prediction"] for r in rows]


def evaluate(refs, hyps, params=None):
    fixed = [rules.correct(h, params) for h in hyps]
    clean = [rules.correct(r, params) for r in refs]
    return {
        "cer_before": cer(refs, hyps), "cer_after": cer(refs, fixed),
        "clean_changed": sum(norm(a) != norm(b) for a, b in zip(refs, clean)) / max(len(refs), 1),
    }, fixed


def worse_examples(refs, hyps, fixed, k):
    """Ví dụ sửa làm CER dòng tăng nhiều nhất."""
    bad = [(cer([r], [f]) - cer([r], [h]), r, h, f) for r, h, f in zip(refs, hyps, fixed)]
    return sorted((b for b in bad if b[0] > 0), reverse=True)[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--examples", type=int, default=30)
    a = ap.parse_args()
    refs, hyps = load(a.run)
    grid = [{}]
    if a.tune:
        grid = [{"min_count": c, "lam": lam, "margin": m}
                for c, lam, m in itertools.product((2, 5, 20), (0.5, 1.0, 1.5), (4.0, 6.0, 8.0, 10.0, 14.0))]
    results = []
    for p in grid:
        m, fixed = evaluate(refs, hyps, p)
        results.append((m["cer_after"], p, m, fixed))
        print(json.dumps({"params": p, **m}, ensure_ascii=False))
    _, p, m, fixed = min(results, key=lambda x: x[0])
    print("TỐT NHẤT:", json.dumps({"params": p, **m}, ensure_ascii=False))
    for d, r, h, f in worse_examples(refs, hyps, fixed, a.examples):
        print(f"+{d:.3f}\n  nhãn : {r}\n  OCR  : {h}\n  sửa  : {f}")


if __name__ == "__main__":
    main()
