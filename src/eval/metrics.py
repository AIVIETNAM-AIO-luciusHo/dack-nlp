"""CER (mức corpus), WER, exact-match trên văn bản chuẩn hóa NFC."""
import unicodedata


def norm(s):
    return unicodedata.normalize("NFC", s)


def edit_distance(a, b):
    """Levenshtein trên hai dãy (chuỗi ký tự hoặc list từ)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _rate(refs, hyps, tok):
    assert len(refs) == len(hyps), "độ dài nhãn và dự đoán khác nhau"
    err = tot = 0
    for r, h in zip(refs, hyps):
        r, h = tok(norm(r)), tok(norm(h))
        err += edit_distance(r, h)
        tot += len(r)
    return err / tot if tot else 0.0


def cer(refs, hyps):
    return _rate(refs, hyps, list)


def wer(refs, hyps):
    return _rate(refs, hyps, str.split)


def exact_match(refs, hyps):
    assert len(refs) == len(hyps)
    if not refs:
        return 0.0
    return sum(norm(r) == norm(h) for r, h in zip(refs, hyps)) / len(refs)


def all_metrics(refs, hyps):
    return {"cer": cer(refs, hyps), "wer": wer(refs, hyps), "exact": exact_match(refs, hyps), "n": len(refs)}
