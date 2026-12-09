"""Fine-tune VietOCR vgg_transformer (T-16). Chạy trong envs/vietocr từ gốc repo:

PYTHONPATH=. envs/vietocr/bin/python -m src.ocr.vietocr_train --iters 40000 [--out work/vietocr_ft]
Ảnh dòng rộng ~570 px ở cao 32 (cấu hình gốc cắt ở 512) nên huấn luyện với image_max_width=1024.
Chọn checkpoint theo CER val (benchmark.run), không dùng test.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

# vietocr/imgaug còn dùng API đã bị bỏ ở NumPy 2 (np.sctypes, np.fromstring nhị phân)
if not hasattr(np, "sctypes"):
    np.sctypes = {"int": [np.int8, np.int16, np.int32, np.int64], "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
                  "float": [np.float16, np.float32, np.float64], "complex": [np.complex64, np.complex128]}
np.fromstring = lambda b, dtype=None, **_: np.frombuffer(b, dtype=dtype)  # create_dataset của vietocr dùng chế độ nhị phân đã bị bỏ

from vietocr.model.trainer import Trainer

from src.ocr.vietocr import CFG_DIR, Cfg, download_weights

EXTRA = "–“”—«»•ç"  # ký tự có trong train nhưng ngoài vocab gốc của VietOCR; thêm vào cuối để chỉ số cũ giữ nguyên
DATA = Path(__file__).resolve().parents[2] / "my-docs/data/data"


class AmpTrainer(Trainer):
    """Trainer gốc không có AMP: thay `step` bằng bản autocast fp16 + GradScaler."""

    def load_weights(self, filename):
        """Như bản gốc, nhưng lớp embed/fc lớn hơn do EXTRA: chép các hàng cũ, hàng mới giữ khởi tạo ngẫu nhiên."""
        sd = torch.load(filename, map_location=self.device)
        for n, p in self.model.named_parameters():
            if n in sd and sd[n].shape != p.shape and sd[n].shape[1:] == p.shape[1:]:
                new = p.detach().clone()
                new[: sd[n].shape[0]] = sd[n]
                sd[n] = new
        self.model.load_state_dict(sd, strict=False)

    def step(self, batch):
        self.model.train()
        b = self.batch_to_device(batch)
        self.scaler = getattr(self, "scaler", torch.amp.GradScaler())
        with torch.autocast("cuda", dtype=torch.float16):
            out = self.model(b["img"], b["tgt_input"], tgt_key_padding_mask=b["tgt_padding_mask"])
            loss = self.criterion(out.view(-1, out.size(2)), b["tgt_output"].view(-1))
        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        return loss.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--valid-every", type=int, default=4000)
    ap.add_argument("--train-list", default="work/ft/train_list.txt")
    ap.add_argument("--val-list", default="work/ft/val500_list.txt")
    ap.add_argument("--out", default="work/vietocr_ft")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = Cfg.load_config_from_file(CFG_DIR / "base.yml")
    cfg.update(Cfg.load_config_from_file(CFG_DIR / "vgg-transformer.yml"))
    cfg["vocab"] += EXTRA
    cfg["pretrain"] = download_weights(cfg["pretrain"])
    cfg["device"] = "cuda"
    cfg["quiet"] = True
    cfg["dataset"].update(data_root=str(DATA), image_max_width=1024, name="ft",
                          train_annotation=str(Path(a.train_list).resolve()), valid_annotation=str(Path(a.val_list).resolve()))
    cfg["trainer"].update(iters=a.iters, batch_size=a.bs, valid_every=a.valid_every, print_every=200, metrics=500,
                          export=str(out / "best.pth"), checkpoint=str(out / "ckpt.pth"), log=str(out / "train.log"))
    cfg["optimizer"]["max_lr"] = a.lr
    cfg["dataloader"]["num_workers"] = 6
    t = AmpTrainer(cfg, pretrained=True)
    # lmdb tạo ở thư mục hiện tại (train_ft/valid_ft): chạy từ work/ để không rác repo
    t.train()
    t.save_weights(str(out / "last.pth"))


if __name__ == "__main__":
    main()
