"""Count character edits in one OCR predictions.csv (NFC Levenshtein alignment)."""

import argparse
import csv
import json
import unicodedata
from collections import Counter
from functools import partial
from pathlib import Path

from src.correct import rules
from src.correct.rules import strip_marks
from src.eval.metrics import norm

KINDS = ("tone", "shape", "case", "missing", "extra", "symbol", "other")
BINS = ("≤20", "21–40", "41–60", ">60")
TONES = str.maketrans("", "", "\u0300\u0301\u0303\u0309\u0323")


def substitution(a, b):
    if a.lower() == b.lower():
        return "case"
    if not a.isalnum() or not b.isalnum():
        return "symbol"
    da, db = (unicodedata.normalize("NFD", c) for c in (a, b))
    if da.translate(TONES) == db.translate(TONES):
        return "tone"
    same_tone = [c for c in da if ord(c) in TONES] == [c for c in db if ord(c) in TONES]
    if same_tone and strip_marks(a) == strip_marks(b):
        return "shape"
    return "other"


def edits(reference, prediction):
    """Trace one optimal alignment. Ties prefer diagonal, deletion, insertion."""
    a, b = norm(reference), norm(prediction)
    counts = Counter()
    if a == b:
        return counts
    d = [list(range(len(b) + 1))]
    for i, x in enumerate(a, 1):
        row = [i]
        prev = d[-1]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j - 1] + (x != y), prev[j] + 1, row[-1] + 1))
        d.append(row)
    i, j = len(a), len(b)
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            i -= 1
            j -= 1
            if a[i] != b[j]:
                counts[substitution(a[i], b[j])] += 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            i -= 1
            counts["missing"] += 1
        else:
            j -= 1
            counts["extra"] += 1
    return counts


def analyze(path, transform=None):
    groups = {b: Counter() for b in BINS}
    examples = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key, ref, hyp = (row[k] for k in ("path", "label", "prediction"))
            if key in seen:
                raise ValueError(f"Duplicate path: {key}")
            seen.add(key)
            if transform:
                hyp = transform(hyp)
            n = len(norm(ref))
            group = groups[BINS[sum(n > t for t in (20, 40, 60))]]
            counts = edits(ref, hyp)
            group.update(counts)
            group.update(lines=1, characters=n)
            examples.append((key, ref, hyp, counts))
    return groups, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--rules", choices=["T10", "T18"])
    parser.add_argument("--data", type=Path, default=rules.DATA)
    args = parser.parse_args()
    transform = None
    if args.rules:
        rules.build(data=args.data)
        params = {"min_count": 2, "lam": 1.5, "margin": 14.0} if args.rules == "T10" else rules.PARAMS

        transform = partial(rules.correct, params=params)

    groups, _ = analyze(args.predictions, transform)
    print(json.dumps(groups, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
