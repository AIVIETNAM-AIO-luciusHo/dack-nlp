"""T-15 hướng B: cắt dòng dài thành đoạn ~25 ký tự cho huấn luyện CTC (nhãn dòng dài làm CTC căn chỉnh kém).

Một dòng chỉ được cắt khi số khe trống rộng giữa các từ trong ảnh == số khoảng trắng của nhãn (căn chỉnh chính xác);
nếu không thì bỏ dòng, tránh nhãn sai. Cắt tại khoảng trắng gần vị trí chia đều theo số ký tự nhất.

python -m src.ocr.paddleocr_ft_segment <data_dir> <train_list.txt> <out_dir> <out_list.txt> [số_dòng=40000]
Danh sách ra có đường dẫn đoạn tương đối so với <data_dir> (đúng với Train.dataset.data_dir của PaddleOCR).
Cần numpy + opencv (có sẵn trong envs/paddle).
"""
import os
import random
import sys
from pathlib import Path

SEG, MINCH = 25, 6


def word_gaps(ink, h):
    """tâm các khe trống rộng (>= 0,2·h cột không mực) giữa các từ, trái → phải; bỏ khe ở mép."""
    blank = ink <= 0.02 * ink.max()
    runs, i = [], 0
    while i < len(blank):
        if blank[i]:
            j = i
            while j < len(blank) and blank[j]:
                j += 1
            if i > 0 and j < len(blank) and j - i >= 0.2 * h:
                runs.append((i + j) // 2)
            i = j
        else:
            i += 1
    return runs


def split_line(img, lab):
    """img: ảnh xám (H, W) -> [(nhãn đoạn, ảnh đoạn)] hoặc None nếu không căn chỉnh được."""
    import cv2

    n = len(lab)
    k = round(n / SEG)
    if k < 2:
        return None
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = bw.sum(0).astype("float32")
    h, w = img.shape
    spaces = [i for i, c in enumerate(lab) if c == " "]
    gaps = word_gaps(ink, h)
    if not spaces or len(gaps) != len(spaces):
        return None
    cuts = [min(range(len(spaces)), key=lambda q: abs(spaces[q] - j * n / k)) for j in range(1, k)]
    if cuts != sorted(set(cuts)):
        return None
    ss = [0] + [spaces[q] + 1 for q in cuts] + [n]
    xs = [0] + [gaps[q] for q in cuts] + [w]
    parts = [(lab[ss[i]:ss[i + 1]].strip(), img[:, xs[i]:xs[i + 1]]) for i in range(k)]
    if any(len(t) < MINCH or c.shape[1] < 8 for t, c in parts):
        return None
    return parts


def main(data, lst, out, outlist, n_max=40000):
    import cv2

    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rel = os.path.relpath(out, data)
    lines = [ln.split("\t", 1) for ln in Path(lst).read_text(encoding="utf8").splitlines() if "\t" in ln]
    random.Random(0).shuffle(lines)
    res, kept = [], 0
    for p, lab in lines:
        if kept >= n_max:
            break
        img = cv2.imread(str(data / p), cv2.IMREAD_GRAYSCALE)
        parts = None if img is None else split_line(img, lab)
        if parts is None:
            continue
        for i, (t, crop) in enumerate(parts):
            name = f"{Path(p).stem}_{i}.jpg"
            cv2.imwrite(str(out / name), crop)
            res.append(f"{rel}/{name}\t{t}")
        kept += 1
    Path(outlist).write_text("\n".join(res) + "\n", encoding="utf8")
    print(f"{kept} dòng → {len(res)} đoạn")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*a[:4], *(int(x) for x in a[4:5]))
