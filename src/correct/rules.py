"""Sửa lỗi dấu bằng luật + tần suất (không LLM).

Thuật toán
1. Tách văn bản thành các "từ" (chuỗi chữ cái); dấu câu, chữ số, khoảng trắng giữ nguyên.
2. Âm tiết (viết thường) có tần suất >= MIN_COUNT trong vi_syllables.txt coi là đúng.
3. Âm tiết lạ hoặc quá hiếm: ứng viên = mọi âm tiết trong từ vựng có cùng chữ gốc khi bỏ hết dấu
   (đổi dấu thanh/dấu mũ/râu). Chọn ứng viên có điểm cao nhất:
       log(tần suất) + LAM * log-bigram(từ trước đã chọn, ứng viên)  (+ bigram với từ sau)
   Âm tiết rất hiếm vẫn được thay nếu ứng viên hơn hẳn: điểm ứng viên > điểm gốc + MARGIN.
4. Trả lại hoa/thường như cũ (chữ in hoa, Viết Hoa, hay nguyên dạng).
Bigram đếm từ vi_corpus.txt, đã bỏ các dòng trùng nhãn val/test (chống rò rỉ), lưu cache ở work/.
`correct` thuần hàm theo cấu hình; tham số chỉnh ở T-10 chỉ trên val.
"""
import itertools
import math
import pickle
import re
import unicodedata
from collections import Counter
from pathlib import Path

DATA = Path("my-docs/data/data")
CACHE = Path("work/correct_cache.pkl")
WORD = re.compile(r"[^\W\d_]+")

# Tham số (T-10 chỉnh trên val)
# T-18: no-op (min_count 0 coi mọi từ là "đã biết", margin vô cực). Trên OCR VietOCR fine-tune (val CER 0,0030) mọi cấu hình
# trong lưới 72 điểm đều làm CER xấu đi (tốt nhất 0,0037; cấu hình T-10 0,0041): nhãn có chính tả cổ ("nghiã") mà OCR đọc đúng.
# Muốn bật lại sửa dấu cho OCR yếu hơn (PaddleOCR gốc): truyền params, ví dụ {"min_count": 2, "lam": 1.5, "margin": 14.0}.
PARAMS = {"min_count": 0, "lam": 1.0, "margin": 1e9}


def strip_marks(s):
    """Bỏ mọi dấu, giữ chữ gốc (đ -> d)."""
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in s if not unicodedata.combining(c))


def tokens(line):
    return [w.lower() for w in WORD.findall(unicodedata.normalize("NFC", line))]


def build(data=DATA, splits="splits", cache=CACHE):
    """Dựng từ vựng + bigram một lần. Bỏ dòng corpus trùng nhãn val/test."""
    data = Path(data)
    uni = {}
    for line in (data / "vi_syllables.txt").read_text(encoding="utf-8").splitlines():
        w, c = line.split("\t")
        uni[unicodedata.normalize("NFC", w)] = int(c)
    labels = dict(x.split("\t", 1) for x in (data / "labels.txt").read_text(encoding="utf-8").splitlines())
    held = set()
    for s in ("val", "test"):
        for p in (Path(splits) / f"{s}.txt").read_text(encoding="utf-8").split():
            held.add(unicodedata.normalize("NFC", labels[p]))
    big, dropped = Counter(), 0
    with open(data / "vi_corpus.txt", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if unicodedata.normalize("NFC", line) in held:
                dropped += 1
                continue
            t = tokens(line)
            big.update(itertools.pairwise(t))
    by_base = {}
    for w in uni:
        by_base.setdefault(strip_marks(w), []).append(w)
    model = {"uni": uni, "big": dict(big), "by_base": by_base, "dropped": dropped}
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(model, f)
    return model


_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        if CACHE.exists():
            with open(CACHE, "rb") as f:
                _MODEL = pickle.load(f)
        else:
            _MODEL = build()
    return _MODEL


def _score(m, w, prev, nxt, lam):
    s = math.log(m["uni"].get(w, 0) + 1)
    big = m["big"]
    if prev:
        s += lam * math.log(big.get((prev, w), 0) + 1)
    if nxt:
        s += lam * math.log(big.get((w, nxt), 0) + 1)
    return s


def _case(orig, new):
    if orig.isupper() and len(orig) > 1:
        return new.upper()
    if orig[0].isupper():
        return new[0].upper() + new[1:]
    return new


def correct(text, params=None):
    p = {**PARAMS, **(params or {})}
    m = _model()
    text = unicodedata.normalize("NFC", text)
    spans = [(x.start(), x.end(), x.group().lower()) for x in WORD.finditer(text)]
    chosen = [w for _, _, w in spans]
    for i, (_, _, w) in enumerate(spans):
        cands = m["by_base"].get(strip_marks(w), [])
        if not cands:
            continue
        prev = chosen[i - 1] if i else None
        nxt = chosen[i + 1] if i + 1 < len(chosen) else None
        known = m["uni"].get(w, 0) >= p["min_count"]
        best = w if known else None
        best_s = _score(m, w, prev, nxt, p["lam"]) + p["margin"] if known else -math.inf
        for c in cands:
            s = _score(m, c, prev, nxt, p["lam"])
            if s > best_s:
                best, best_s = c, s
        chosen[i] = best or w
    out, pos = [], 0
    for (a, b, w), c in zip(spans, chosen):
        out.append(text[pos:a])
        out.append(_case(text[a:b], c) if c != w else text[a:b])
        pos = b
    out.append(text[pos:])
    return "".join(out)
