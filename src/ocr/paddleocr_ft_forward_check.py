"""Kiểm tra nạp trọng số + forward 1 batch (CPU) cho config PaddleOCR: python paddleocr_ft_forward_check.py <config.yml> <init.pdparams> (chạy từ work/PaddleOCR, PYTHONPATH=.)."""
import sys
from pathlib import Path

import paddle
import yaml

paddle.set_device("cpu")
from ppocr.modeling.architectures import build_model
from ppocr.postprocess import build_post_process

cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
post = build_post_process(cfg["PostProcess"], cfg["Global"])
cfg["Architecture"]["Head"]["out_channels_list"] = {"CTCLabelDecode": len(post.character), "NRTRLabelDecode": len(post.character) + 3}
m = build_model(cfg["Architecture"]); m.eval()
sd = paddle.load(sys.argv[2])
own = m.state_dict()
miss = [k for k in own if k not in sd]; bad = [k for k in sd if k in own and list(sd[k].shape) != list(own[k].shape)]
print("params(M)", sum(int(p.numel()) for p in m.parameters()) / 1e6, "missing", len(miss), miss[:4], "shape-mismatch", bad[:4])
m.set_state_dict({k: v for k, v in sd.items() if k in own and k not in bad})
out = m(paddle.randn([2, 3, 48, 1024]))
o = out["ctc"] if isinstance(out, dict) else out
print("ctc out", o.shape, "classes", len(post.character))
