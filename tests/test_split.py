import random

from src.data.split import split


def _rows(n=2000, seed=0):
    r = random.Random(seed)
    labels = [f"nhãn {r.randrange(n // 2)}" for _ in range(n)]  # nhiều nhãn trùng
    return [(f"images/{i:06d}.jpg", s) for i, s in enumerate(labels)]


def test_disjoint_and_complete():
    rows = _rows()
    p = split(rows)
    allp = p["train"] + p["val"] + p["test"]
    assert len(allp) == len(set(allp)) == len(rows)


def test_duplicate_labels_same_split():
    rows = _rows()
    p = split(rows)
    where = {img: n for n, v in p.items() for img in v}
    seen = {}
    for img, label in rows:
        assert seen.setdefault(label, where[img]) == where[img]


def test_ratio_and_determinism():
    rows = _rows(4000)
    p = split(rows)
    assert abs(len(p["val"]) / 4000 - 0.05) < 0.02
    assert abs(len(p["test"]) / 4000 - 0.05) < 0.02
    assert p == split(list(reversed(rows)))  # không phụ thuộc thứ tự đầu vào
