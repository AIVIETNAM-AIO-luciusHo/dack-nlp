# TN2: PP-OCRv5_server_rec cho tiếng Việt (T-15, Refs #47) — chuẩn bị cho Colab

Mobile (66 MB) bão hòa ở CER val300 ≈ 0,19 sau 3 giai đoạn (xem `paddleocr-finetune.md`); thử mô hình lớn hơn. **Chưa train** (RTX 3050 6 GB không đủ); chỉ kiểm tra nạp trọng số + forward.

- Config: `src/ocr/paddleocr_ft_server.yml` = `paddleocr_ft_latin.yml` với Backbone `PPHGNetV2_B4` (text_rec), `algorithm: SVTR_HGNet`, ảnh 48×1024, bs8. 35,6 M tham số.
- Pretrained: `https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv5_server_rec_pretrained.pdparams` (214.594.738 B), sha256 `8ce5dfc1294af6ee680d562841a9909257d6a9a9242387c2e8dc50ea8f647143`.
- Init: chép 138/248 hàng CTC cho ký tự trùng `ppocrv5_dict.txt` (còn lại ngẫu nhiên; sau vài trăm bước có thể thử `paddleocr_ft_fixrows.py`).
- Kiểm tra (CPU): nạp init_server → chỉ thiếu 2 khóa NRTR đã xóa chủ ý, không lệch shape; forward `[2,3,48,1024]` → CTC `[2,128,248]`.

## Lệnh (từ gốc repo đã dựng như `paddleocr-finetune.md` §1; `ROOT=$PWD`)
```bash
curl -L -o work/ft/server_pretrained.pdparams https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv5_server_rec_pretrained.pdparams
sha256sum work/ft/server_pretrained.pdparams   # phải khớp ở trên
cd work/PaddleOCR && export PYTHONPATH=.
python $ROOT/src/ocr/paddleocr_ft_init.py ../ft/server_pretrained.pdparams ../ft/vi_dict.txt ../ft/init_server.pdparams ppocr/utils/dict/ppocrv5_dict.txt
python $ROOT/src/ocr/paddleocr_ft_forward_check.py $ROOT/src/ocr/paddleocr_ft_server.yml ../ft/init_server.pdparams
nohup python tools/train.py -c $ROOT/src/ocr/paddleocr_ft_server.yml \
  -o Train.loader.num_workers=2 Train.loader.batch_size_per_card=32 Optimizer.lr.learning_rate=0.0003 \
     Global.epoch_num=3 "Global.eval_batch_step=[0,500]" Global.save_model_dir=/content/out_server > /content/train_server.log 2>&1 &
```
`pretrained_model` mặc định `../ft/init_server`. Hạ bs (24/16) nếu hết VRAM; lr 1e-4–3e-4. Colab: giữ tab mở, chép `latest.pdparams`/`best_accuracy.pdparams` lên Drive định kỳ.
Đo: `PADDLE_FT_NAME=PP-OCRv5_server_rec src/ocr/paddleocr_ft_eval.sh <ckpt_không_đuôi> 300 src/ocr/paddleocr_ft_server.yml` (adapter đọc tên mô hình từ `PADDLE_FT_NAME`). Điểm dừng: CER val300 < 0,13.
