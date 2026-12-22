"""T-15: tạo danh sách huấn luyện/đánh giá cho PaddleOCR (SimpleDataSet: `đường_dẫn_ảnh<TAB>nhãn`) từ splits/*.txt.

python -m src.ocr.paddleocr_ft_lists --data my-docs/data/data --splits splits --out work/ft
Ghi train_list.txt (chỉ ảnh trong splits/train.txt), val_list.txt, val500_list.txt (500 dòng đầu của val) và vi_dict.txt.
Không đọc test.
"""
import argparse
import shutil
from pathlib import Path

from src.data.split import read_labels


def make_lists(data, splits, out):
    data, splits, out = Path(data), Path(splits), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    labels = dict(read_labels(data / "labels.txt"))
    for name in ("train", "val"):
        ids = splits.joinpath(f"{name}.txt").read_text(encoding="utf-8").split()
        lines = [f"{i}\t{labels[i]}" for i in ids]
        out.joinpath(f"{name}_list.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if name == "val":
            out.joinpath("val500_list.txt").write_text("\n".join(lines[:500]) + "\n", encoding="utf-8")
    shutil.copy(data / "vi_dict.txt", out / "vi_dict.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="my-docs/data/data")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--out", default="work/ft")
    make_lists(**vars(ap.parse_args()))
