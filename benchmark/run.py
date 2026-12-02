"""Chạy một mô hình OCR trên một tập và ghi results/<run-id>/{meta,metrics,predictions}.

python -m benchmark.run --model vietocr --split val [--limit N]
Mô hình: src/ocr/<tên>.py có class Model với predict(paths) -> list[str] (cùng độ dài, thứ tự).
"""
import argparse
import csv
import hashlib
import importlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from src.eval.metrics import all_metrics

SEED = 42  # seed của split (src/data/split.py)
BATCH = 32


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cmd(*a):
    try:
        return subprocess.run(a, check=False, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001 - lệnh phụ (git, nvidia-smi) lỗi thì bỏ qua
        return ""


def hardware():
    gpu = _cmd("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader")
    return {"cpu": platform.processor() or platform.machine(), "python": sys.version.split()[0],
            "os": platform.platform(), "gpu": gpu or None}


def load_split(data, splits, split, limit=None):
    labels = {}
    for line in (Path(data) / "labels.txt").read_text(encoding="utf-8").splitlines():
        p, t = line.split("\t", 1)
        labels[p] = t
    paths = (Path(splits) / f"{split}.txt").read_text(encoding="utf-8").split()
    if limit:
        paths = paths[:limit]
    return paths, [labels[p] for p in paths]


def predict_all(model, abs_paths):
    """Dự đoán theo lô; lô lỗi được thử lại từng ảnh, ảnh vẫn lỗi thì dự đoán rỗng và đếm."""
    preds, failed = [], 0
    for i in range(0, len(abs_paths), BATCH):
        chunk = abs_paths[i:i + BATCH]
        try:
            out = model.predict(chunk)
            assert len(out) == len(chunk), "predict trả sai số lượng"
        except Exception:  # noqa: BLE001 - lệnh phụ (git, nvidia-smi) lỗi thì bỏ qua
            out = []
            for p in chunk:
                try:
                    out.append(model.predict([p])[0])
                except Exception as e:  # noqa: BLE001
                    print(f"LỖI {p}: {e}", file=sys.stderr)
                    out.append("")
                    failed += 1
        preds.extend(out)
    return preds, failed


def run(model, model_name, split, data="my-docs/data/data", splits="splits", out="results", limit=None, cmd=""):
    paths, refs = load_split(data, splits, split, limit)
    t0 = time.perf_counter()
    preds, failed = predict_all(model, [str(Path(data) / p) for p in paths])
    dt = time.perf_counter() - t0
    m = all_metrics(refs, preds)
    m.update(sec_per_image=dt / max(len(paths), 1), failed=failed, split=split)
    run_id = f"{model_name}-{split}{'-n' + str(limit) if limit else ''}-{datetime.now():%Y%m%d-%H%M%S}"
    d = Path(out) / run_id
    d.mkdir(parents=True)
    meta = {
        "run_id": run_id, "model": model_name,
        "weights": getattr(model, "weights", None),  # phiên bản/hash trọng số do adapter khai báo
        "command": cmd, "commit": _cmd("git", "rev-parse", "HEAD"),
        "dirty": bool(_cmd("git", "status", "--porcelain")), "date": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED, "split": split, "limit": limit, "n": len(paths),
        "split_sha256": sha256(Path(splits) / f"{split}.txt"), "hardware": hardware(),
    }
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(d / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "prediction"])
        w.writerows(zip(paths, refs, preds))
    return d, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--data", default="my-docs/data/data")
    a = ap.parse_args()
    model = importlib.import_module(f"src.ocr.{a.model}").Model()
    d, m = run(model, a.model, a.split, data=a.data, limit=a.limit, cmd=" ".join(["python", "-m", "benchmark.run"] + sys.argv[1:]))
    print(d, json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
