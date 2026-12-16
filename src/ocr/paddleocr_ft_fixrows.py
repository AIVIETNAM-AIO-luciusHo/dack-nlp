"""T-15 hướng A: ghi đè hàng CTC của ký tự Việt không có trong từ điển tiền huấn luyện bằng trung bình hàng của chữ gốc (bỏ dấu) và chữ có dấu mũ/râu/trăng đã có, cộng nhiễu nhỏ.

Chạy trong envs/paddle từ work/PaddleOCR:
PYTHONPATH=. python $ROOT/src/ocr/paddleocr_ft_fixrows.py <ckpt.pdparams> <vi_dict.txt> <pretrained_dict.txt> <out.pdparams>
"""
import sys
import unicodedata as ud

import numpy as np
import paddle
from ppocr.postprocess.rec_postprocess import CTCLabelDecode

src, vi_dict, old_dict, out = sys.argv[1:5]
old = set(CTCLabelDecode(character_dict_path=old_dict, use_space_char=True).character)
new = CTCLabelDecode(character_dict_path=vi_dict, use_space_char=True).character
idx = {c: i for i, c in enumerate(new)}
sd = paddle.load(src)
w, b = sd["head.ctc_head.fc.weight"].numpy().copy(), sd["head.ctc_head.fc.bias"].numpy().copy()
SHAPE = {"̂", "̆", "̛"}  # mũ, trăng, râu
rng = np.random.default_rng(0)
fixed = 0
for c in new:
    if c in old or c not in idx or len(ud.normalize("NFD", c)) < 2:
        continue
    d = ud.normalize("NFD", c)
    base, marks = d[0], [m for m in d[1:]]
    cand = [base]
    shape = [m for m in marks if m in SHAPE]
    if shape:  # chữ gốc + dấu mũ/trăng/râu (vd ậ → â)
        cand.append(ud.normalize("NFC", base + shape[0]))
    cand = [x for x in cand if x in idx and (x in old)]
    if not cand:
        continue
    i = idx[c]
    w[:, i] = np.mean([w[:, idx[x]] for x in cand], 0) + rng.normal(0, 0.01, w.shape[0])
    b[i] = np.mean([b[idx[x]] for x in cand])
    fixed += 1
sd["head.ctc_head.fc.weight"], sd["head.ctc_head.fc.bias"] = paddle.to_tensor(w), paddle.to_tensor(b)
paddle.save(sd, out)
print(f"đã khởi tạo lại {fixed} hàng; lưu {out}")
