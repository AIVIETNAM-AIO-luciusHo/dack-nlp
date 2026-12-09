"""T-13: bảng MVP trên TEST + kiểm tra rò rỉ + phân tích lỗi val.

python -m benchmark.mvp_table --paddle results/<test run> --vietocr results/<test run> \
    --vietocr-val results/<val run> [--out results/MVP_TABLE.md]
Dòng "luật" = correct() (PARAMS đã chốt, không chỉnh theo test) trên dự đoán test của VietOCR.
"""
import argparse
import csv
import json
import unicodedata
from pathlib import Path

from src.correct import rules
from src.eval.metrics import cer, exact_match, norm, wer


def load(run, want):
    run = Path(run)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    assert meta["split"] == want, f"{run}: split={meta['split']}, cần {want}"
    with open(run / "predictions.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return meta, [r["path"] for r in rows], [r["label"] for r in rows], [r["prediction"] for r in rows]


def row(name, refs, hyps):
    return f"| {name} | {cer(refs, hyps):.4f} | {wer(refs, hyps):.4f} | {exact_match(refs, hyps):.4f} |"


def leak_report(data, splits, metas):
    labels = dict(x.split("\t", 1) for x in (Path(data) / "labels.txt").read_text(encoding="utf-8").splitlines())
    sp = {s: (Path(splits) / f"{s}.txt").read_text(encoding="utf-8").split() for s in ("train", "val", "test")}
    out = [f"- test ∩ train (đường dẫn ảnh): {len(set(sp['test']) & set(sp['train']))}; test ∩ val: {len(set(sp['test']) & set(sp['val']))}"]
    txt = {s: {norm(labels[p]) for p in v} for s, v in sp.items()}
    out.append(f"- test ∩ train (nội dung nhãn trùng nguyên văn): {len(txt['test'] & txt['train'])}")
    import hashlib
    h = hashlib.sha256((Path(splits) / "test.txt").read_bytes()).hexdigest()
    ok = all(m["split_sha256"] == h for m in metas)
    out.append(f"- sha256 splits/test.txt = {h[:16]}…; khớp meta.json của các run test: {ok}")
    held = txt["val"] | txt["test"]
    with open(Path(data) / "vi_corpus.txt", encoding="utf-8") as f:
        n = sum(unicodedata.normalize("NFC", ln.rstrip("\n")) in held for ln in f)
    d = rules._model()["dropped"]
    out.append(f"- corpus: {n} dòng trùng nhãn val/test; rules.build đã loại {d} dòng → khớp: {n == d}")
    return out, ok and n == d and not (set(sp["test"]) & set(sp["train"]))


TONES = {"\u0300", "\u0301", "\u0303", "\u0309", "\u0323"}


def strip_tone(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if c not in TONES)


def _align(a, b):
    """Số lỗi ký tự (thay/xóa/chèn), số lần thay thuần dấu (cùng chữ gốc, khác dấu) và thuần dấu thanh, qua truy vết Levenshtein."""
    n, m = len(a), len(b)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    i, j, errs, pure, tone = n, m, 0, 0, 0
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]:
                errs += 1
                x, y = a[i - 1], b[j - 1]
                pure += rules.strip_marks(x.lower()) == rules.strip_marks(y.lower()) and x.lower() != y.lower()
                tone += strip_tone(x.lower()) == strip_tone(y.lower()) and x.lower() != y.lower()
            i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            errs, i = errs + 1, i - 1
        else:
            errs, j = errs + 1, j - 1
    return errs, pure, tone


def error_analysis(refs, hyps):
    wrong = [(norm(r), norm(h)) for r, h in zip(refs, hyps) if norm(r) != norm(h)]
    case_only = sum(r.lower() == h.lower() for r, h in wrong)
    errs = pure = tone = 0
    for r, h in wrong:
        e, p, tn = _align(r, h)
        errs, pure, tone = errs + e, pure + p, tone + tn
    return len(refs), len(wrong), case_only, errs, pure, tone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paddle", required=True)
    ap.add_argument("--vietocr", required=True)
    ap.add_argument("--vietocr-val", required=True)
    ap.add_argument("--data", default="my-docs/data/data")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--out", default="results/MVP_TABLE.md")
    a = ap.parse_args()
    mp, _, rp, hp = load(a.paddle, "test")
    mv, _, rv, hv = load(a.vietocr, "test")
    assert rp == rv, "hai run test khác nhãn/thứ tự"
    fixed = [rules.correct(h) for h in hv]
    leak, leak_ok = leak_report(a.data, a.splits, [mp, mv])
    n, w, c, e, p, tn = error_analysis(*load(a.vietocr_val, "val")[2:])
    md = [f"# MVP — kết quả trên TEST (n={len(rv)})", "",
          "| Hệ thống | CER | WER | Exact |", "|---|---|---|---|",
          row("PaddleOCR gốc (PP-OCRv6 medium)", rp, hp), row("VietOCR (vgg_transformer)", rv, hv),
          row("VietOCR + sửa dấu bằng luật", rv, fixed), "",
          f"Tham số `correct()` đã chốt trên val: {rules.PARAMS}. Không chỉnh theo test.", "",
          "## Kiểm tra rò rỉ", *leak, f"- kết luận: {'ĐẠT' if leak_ok else 'KHÔNG ĐẠT'}", "",
          "## Phân tích lỗi VietOCR trên val",
          f"- {w}/{n} dòng sai; trong đó {c} dòng chỉ sai hoa/thường",
          f"- {p}/{e} lỗi ký tự ({p / max(e, 1):.1%}) là thuần dấu (cùng chữ gốc, khác dấu): đó là phần tối đa bộ sửa dấu có thể sửa (tính cả đ↔d, dấu mũ/râu)",
          f"- chỉ riêng dấu thanh (sắc/huyền/hỏi/ngã/nặng): {tn}/{e} ({tn / max(e, 1):.1%})",
          ""]
    Path(a.out).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
