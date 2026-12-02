"""Chia train/val/test cố định (seed 42, 90/5/5); nhãn trùng nằm cùng một tập.

Chạy: python -m src.data.split [--data my-docs/data/data] [--out splits]
"""
import argparse
import random
from pathlib import Path

SEED = 42
FRACTIONS = (("val", 0.05), ("test", 0.05))  # phần còn lại là train


def read_labels(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        img, label = line.split("\t", 1)
        rows.append((img, label))
    return rows


def split(rows, seed=SEED):
    """rows: [(đường dẫn ảnh, nhãn)] -> {"train","val","test": [đường dẫn đã sắp xếp]}."""
    groups = {}
    for img, label in rows:
        groups.setdefault(label, []).append(img)
    keys = sorted(groups)  # sắp xếp trước khi xáo để kết quả không phụ thuộc thứ tự file
    random.Random(seed).shuffle(keys)
    total = len(rows)
    out = {"train": [], "val": [], "test": []}
    names = [n for n, _ in FRACTIONS]
    target = {n: round(total * f) for n, f in FRACTIONS}
    cur = 0
    for k in keys:
        # nhóm nhãn trùng đi nguyên khối; tập val rồi test được lấp đầy theo thứ tự
        while cur < len(names) and len(out[names[cur]]) >= target[names[cur]]:
            cur += 1
        dest = names[cur] if cur < len(names) else "train"
        out[dest].extend(groups[k])
    return {n: sorted(v) for n, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="my-docs/data/data")
    ap.add_argument("--out", default="splits")
    a = ap.parse_args()
    parts = split(read_labels(Path(a.data) / "labels.txt"))
    Path(a.out).mkdir(exist_ok=True)
    for n, v in parts.items():
        (Path(a.out) / f"{n}.txt").write_text("\n".join(v) + "\n", encoding="utf-8")
        print(f"{n}: {len(v)}")
    allp = [p for v in parts.values() for p in v]
    assert len(allp) == len(set(allp)), "các tập giao nhau"
    print("tổng:", len(allp))


if __name__ == "__main__":
    main()
