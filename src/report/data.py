"""Đọc số liệu cuối cho báo cáo/giao diện: bảng test, val-vs-test, phân loại lỗi. Chỉ đọc results/ và docs/report/ trong git."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# 6 dòng đề yêu cầu -> tiền tố tên dòng trong results/TABLE_FINAL.md
ASSIGNMENT = [
    ("PaddleOCRv6 gốc", "PaddleOCR gốc"),
    ("PaddleOCRv6 fine-tune", "PaddleOCR fine-tune (OCR tốt nhất)"),
    ("VietOCR", "VietOCR gốc"),
    ("DeepSeek-OCR", "DeepSeek-OCR"),
    ("OCR tốt nhất + luật", "PaddleOCR fine-tune + luật"),
    ("OCR tốt nhất + LLM DeepSeek", "PaddleOCR fine-tune + LLM"),
]
EXTRA = [("VietOCR fine-tune (mở rộng)", "VietOCR fine-tune"), ("PaddleOCR gốc + luật (đối chứng)", "PaddleOCR gốc + luật")]
# hệ thống -> tiền tố thư mục results để lấy val
VAL_RUNS = {"PaddleOCR gốc": "paddleocr_orig", "VietOCR gốc": "vietocr", "VietOCR fine-tune": "vietocr_ft",
            "DeepSeek-OCR": "deepseek-ocr", "PaddleOCR fine-tune": "paddleocr_ft", "PaddleOCR fine-tune + LLM": "paddleocr_ft+llm"}


def _num(s):
    try:
        return float(s)
    except ValueError:
        return None


def parse_final_table(path=ROOT / "results" / "TABLE_FINAL.md"):
    """Bảng markdown đầu tiên của TABLE_FINAL.md -> list dict(name, cer, wer, exact, n, sec, source)."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or line.startswith("|---") or "Hệ thống" in line:
            if rows and not line.startswith("|"):
                break
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        rows.append({"name": c[0], "cer": _num(c[1]), "wer": _num(c[2]), "exact": _num(c[3]),
                     "n": int(c[4]) if c[4].isdigit() else None, "sec": _num(c[5]), "source": c[6].strip("`")})
    return rows


def pick(rows, prefix):
    for r in rows:
        if r["name"].startswith(prefix):
            return r
    return None


def assignment_rows(rows):
    """Đủ 6 dòng theo đề (dòng thiếu -> chỉ có tên, số None), thứ tự như đề."""
    return [{**(pick(rows, pre) or {"cer": None, "wer": None, "exact": None, "n": None, "sec": None, "source": ""}),
             "name": label} for label, pre in ASSIGNMENT]


def extra_rows(rows):
    return [{**r, "name": label} for label, pre in EXTRA if (r := pick(rows, pre))]


def metrics_of(prefix, split, results=ROOT / "results"):
    """metrics.json của run mới nhất `<prefix>-<split>-*` (tên đúng, không lẫn tiền tố dài hơn)."""
    runs = sorted(d for d in Path(results).glob(f"{prefix}-{split}-*") if re.fullmatch(rf"{re.escape(prefix)}-{split}-\d+(-.*)?", d.name))
    runs = [d for d in runs if (d / "metrics.json").is_file() and "val20" not in d.name]
    return json.loads((runs[-1] / "metrics.json").read_text(encoding="utf-8")) if runs else None


def val_vs_test(results=ROOT / "results"):
    out = []
    for name, prefix in VAL_RUNS.items():
        v, t = metrics_of(prefix, "val", results), metrics_of(prefix, "test", results)
        if v and t:
            out.append({"name": name, "val": v["cer"], "test": t["cer"]})
    return out


def error_table(path=ROOT / "docs" / "report" / "error-analysis.md"):
    """Bảng phân loại lỗi (mục đầu của error-analysis.md) -> list dict(name, <loại lỗi>…, total, cer)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("| Hệ thống"))
    head = [x.strip() for x in lines[i].strip().strip("|").split("|")]
    rows = []
    for ln in lines[i + 2:]:
        if not ln.startswith("|"):
            break
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        name = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", c[0])
        rows.append({"name": name, **{h: int(v) for h, v in zip(head[1:-1], c[1:-1])}, "cer": float(c[-1].rstrip("%")) / 100})
    return rows


def leak_summary(path=ROOT / "results" / "TABLE_FINAL.md"):
    text = Path(path).read_text(encoding="utf-8")
    sec = text.split("## Kiểm tra rò rỉ", 1)[1].split("\n## ", 1)[0]
    return [ln[2:].strip() for ln in sec.splitlines() if ln.startswith("- ")]
