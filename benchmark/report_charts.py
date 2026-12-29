"""Vẽ đồ thị cho báo cáo từ số liệu đã chốt (không chạy lại mô hình).

python -m benchmark.report_charts [--out docs/report/figures]   (cần matplotlib; số liệu: results/TABLE_FINAL.md, results/*/metrics.json)
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.report import data

DROP = []  # tiền tố tên hệ thống không vẽ (đặt bởi --drop)
BLUE, GREEN, GREY = "#1e64c8", "#1ea078", "#8a8f98"


def _keep(rows, key="name"):
    return [r for r in rows if not any(r[key].startswith(d) for d in DROP)]


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(Path(out) / name, dpi=200)
    plt.close(fig)


def fig_cer_test(rows, out):
    d = sorted((r for r in _keep(rows) if r["cer"]), key=lambda r: r["cer"], reverse=True)
    best = min(r["cer"] for r in d)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.barh([r["name"] for r in d], [r["cer"] for r in d], color=[GREEN if r["cer"] == best else BLUE for r in d])
    ax.set_xscale("log")
    ax.set_xlabel("CER trên test (thang log, thấp hơn là tốt hơn)")
    for y, r in enumerate(d):
        ax.text(r["cer"] * 1.12, y, f"{r['cer']:.3%}", va="center", fontsize=8)
    ax.set_xlim(right=max(r["cer"] for r in d) * 3)
    _save(fig, out, "fig1_cer_test.png")


def fig_val_test(out):
    d = _keep(data.val_vs_test())
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    w = 0.38
    xs = range(len(d))
    ax.bar([x - w / 2 for x in xs], [r["val"] for r in d], w, label="val", color=GREY)
    ax.bar([x + w / 2 for x in xs], [r["test"] for r in d], w, label="test", color=BLUE)
    ax.set_yscale("log")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r["name"].replace(" ", "\n", 1) for r in d], fontsize=7)
    ax.set_ylabel("CER (log)")
    ax.legend()
    _save(fig, out, "fig2_val_vs_test.png")


def fig_speed(rows, out):
    d = [r for r in _keep(rows) if r["cer"] and r["sec"]]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for r in d:
        ax.scatter(r["sec"], r["cer"], s=70)
        ax.annotate(r["name"], (r["sec"], r["cer"]), textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("giây / ảnh (log; máy khác nhau, tham khảo)")
    ax.set_ylabel("CER test (log)")
    _save(fig, out, "fig3_cer_vs_speed.png")


def fig_post(final, rows6, out):
    g = {r["name"]: r["cer"] for r in final}
    orig_rule = next(r["cer"] for r in final if r["name"].startswith("PaddleOCR gốc + luật"))
    groups = {"PaddleOCR gốc": [("OCR", rows6[0]["cer"]), ("+ luật", orig_rule)],
              "PaddleOCR fine-tune": [("OCR", rows6[1]["cer"]), ("+ luật", rows6[4]["cer"]), ("+ LLM", rows6[5]["cer"])]}
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    colors = {"OCR": BLUE, "+ luật": GREEN, "+ LLM": "#d9822b"}
    x = 0.0
    ticks, labels = [], []
    for gname, bars in groups.items():
        start = x
        for step, cer in bars:
            ax.bar(x, cer, 0.8, color=colors[step], label=step if step not in ax.get_legend_handles_labels()[1] else None)
            ax.text(x, cer * 1.1, f"{cer:.2%}", ha="center", fontsize=7)
            x += 1
        ticks.append((start + x - 1) / 2)
        labels.append(gname)
        x += 0.8
    ax.set_yscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_ylabel("CER test (log)")
    ax.legend()
    assert g  # bảng không rỗng
    _save(fig, out, "fig4_postprocess.png")


def fig_errors(out):
    errs = _keep(data.error_table())
    cats = [c for c in errs[0] if c not in ("name", "Tổng", "cer")]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    left = [0.0] * len(errs)
    for c in cats:
        vals = [e[c] / e["Tổng"] for e in errs]
        ax.barh([e["name"] for e in errs], vals, left=left, label=c)
        left = [a + b for a, b in zip(left, vals)]
    ax.invert_yaxis()
    ax.set_xlabel("Tỉ lệ các loại lỗi ký tự (test)")
    ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    _save(fig, out, "fig5_error_types.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/report/figures")
    ap.add_argument("--drop", nargs="*", default=[], help="bỏ các hệ thống có tên bắt đầu bằng chuỗi này (vd. VietOCR fine-tune VietOCR\\ FT)")
    args = ap.parse_args()
    out = Path(args.out)
    DROP.extend(args.drop)
    out.mkdir(parents=True, exist_ok=True)
    final = data.parse_final_table()
    rows6 = data.assignment_rows(final)
    fig_cer_test(rows6 + data.extra_rows(final), out)
    fig_val_test(out)
    fig_speed(rows6 + data.extra_rows(final), out)
    fig_post(final, rows6, out)
    fig_errors(out)
    print("đã ghi", *sorted(p.name for p in out.glob("fig*.png")))


if __name__ == "__main__":
    main()
