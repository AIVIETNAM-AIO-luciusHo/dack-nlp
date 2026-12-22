"""T-22: bảng cuối trên TEST, mỗi dòng đúng một run test; số tính lại từ predictions.csv.

python -m benchmark.final_table --row "Tên|results/<run test>" --row "Tên + luật|results/<run test>|rules" \
    --row "Tên|NA:lý do" [--out results/TABLE_FINAL.md]
Dòng `|rules`: áp correct() (PARAMS đã chốt trên val) lên dự đoán của run; `|rules:{"min_count":2,"lam":1.5,"margin":14.0}` đặt tham số tường minh.
`NA:lý do`: không có số, vẫn ghi vào bảng. Thư mục run chưa tồn tại: dòng hiện "chưa có" thay vì lỗi.
`--split val` dựng bảng trên val (đối chiếu, không dùng để báo cáo); mặc định test.
Kiểm tra rò rỉ dùng lại benchmark.mvp_table.leak_report.
"""
import argparse
import json
from pathlib import Path

from benchmark.mvp_table import leak_report, load
from src.correct import rules
from src.eval.metrics import cer, exact_match, wer


def make_row(spec, split="test"):
    name, src, *opt = spec.split("|")
    if src.startswith("NA:"):
        return f"| {name} | — | — | — | — | — | không có số: {src[3:]} |", None
    if not Path(src).is_dir():
        return f"| {name} | chưa có | — | — | — | — | `{src}` chưa tồn tại |", None
    meta, paths, refs, hyps = load(src, split)
    order = Path(f"splits/{split}.txt").read_text(encoding="utf-8").split()
    assert paths == order, f"{src}: thứ tự path khác splits/{split}.txt"
    saved = json.loads((Path(src) / "metrics.json").read_text(encoding="utf-8"))
    if opt:
        assert opt[0] == "rules" or opt[0].startswith("rules:"), f"tùy chọn lạ: {opt[0]}"
        params = json.loads(opt[0][6:]) if opt[0].startswith("rules:") else None
        hyps = [rules.correct(h, params) for h in hyps]
    else:  # run gốc: số lưu trong metrics.json phải khớp số tính lại
        assert abs(saved["cer"] - cer(refs, hyps)) < 1e-9, f"{src}: metrics.json lệch predictions.csv"
    t = f"{saved['sec_per_image']:.3f}" if "sec_per_image" in saved and not opt else "—"
    return (f"| {name} | {cer(refs, hyps):.5f} | {wer(refs, hyps):.4f} | {exact_match(refs, hyps):.4f} "
            f"| {len(refs)} | {t} | `{src}`{' + correct(' + (opt[0][6:] or 'PARAMS') + ')' if opt else ''} |"), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", action="append", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--data", default="my-docs/data/data")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--out", default="results/TABLE_FINAL.md")
    a = ap.parse_args()
    rows, metas = zip(*(make_row(s, a.split) for s in a.row))
    leak, ok = leak_report(a.data, a.splits, [m for m in metas if m and a.split == "test"])
    md = [f"# Bảng cuối trên {a.split.upper()}", "",
          "| Hệ thống | CER | WER | Exact | n | s/ảnh | Nguồn |", "|---|---|---|---|---|---|---|", *rows, "",
          f"Tham số `correct()` mặc định (chốt trên val: {rules.PARAMS}). Mỗi dòng đúng một run {a.split}, không chỉnh theo test.", "",
          "## Kiểm tra rò rỉ", *leak, f"- kết luận: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}", ""]
    Path(a.out).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
