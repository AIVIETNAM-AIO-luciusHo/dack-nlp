"""Khởi tạo fine-tune PP-OCRv6 small rec cho vi_dict (T-15): chép hàng fc của CTC cho ký tự trùng từ điển v6, ký tự mới để ngẫu nhiên.

Chạy trong envs/paddle, từ work/PaddleOCR (cần ppocr):
PYTHONPATH=. python $ROOT/src/ocr/paddleocr_ft_init.py <pretrained.pdparams> <vi_dict.txt> <out.pdparams> [dict_của_pretrained]
(v6 gốc thiếu hầu hết chữ Việt xếp chồng dấu như ạ ậ ệ ... nên đầu CTC phải đổi từ điển.)
"""
import sys

import numpy as np
import paddle
from ppocr.postprocess.rec_postprocess import CTCLabelDecode

src, vi_dict, out = sys.argv[1:4]
V6 = sys.argv[4] if len(sys.argv) > 4 else "ppocr/utils/dict/ppocrv6_dict.txt"  # từ điển của mô hình tiền huấn luyện
old = CTCLabelDecode(character_dict_path=V6, use_space_char=True).character
new = CTCLabelDecode(character_dict_path=vi_dict, use_space_char=True).character
sd = paddle.load(src)
w, b = sd["head.ctc_head.fc.weight"].numpy(), sd["head.ctc_head.fc.bias"].numpy()
assert w.shape[1] == len(old), (w.shape, len(old))
oi = {c: i for i, c in enumerate(old)}
rng = np.random.default_rng(0)
nw = rng.normal(0, 0.02, (w.shape[0], len(new))).astype("float32")
nb = np.zeros(len(new), "float32")
hit = 0
for i, c in enumerate(new):
    if c in oi:
        nw[:, i], nb[i] = w[:, oi[c]], b[oi[c]]
        hit += 1
sd["head.ctc_head.fc.weight"], sd["head.ctc_head.fc.bias"] = paddle.to_tensor(nw), paddle.to_tensor(nb)
for k in [k for k in sd if k.startswith("head.gtc_head") and ("embedding" in k or "tgt_word_prj" in k)]:
    del sd[k]  # đầu NRTR (phụ trợ khi huấn luyện) khởi tạo lại theo từ điển mới
paddle.save(sd, out)
print(f"chép {hit}/{len(new)} hàng fc từ v6; lưu {out}")
