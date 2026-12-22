# Fine-tune PaddleOCR rec cho tiếng Việt (T-15, #47) — hướng dẫn train lại / tiếp tục

**Trạng thái: ĐẠT** qua bản Colab (§0): test CER 0,00246, val CER 0,00214 (bản gốc 0,1345/0,1328). Các mục §1–§5 là lịch sử các hướng cục bộ **không đạt** (CER val300 tốt nhất 0,1907), giữ để tham khảo.
Không commit trọng số/dữ liệu. Mọi lệnh chạy từ gốc repo (`ROOT=$PWD`), đường dẫn tương đối.

## 0. Bản đạt (Colab T4, Kiên)

Config `src/ocr/paddleocr_ft.yml` (PP-OCRv6 small rec, 48×1536, bs16, AMP O1, lr 2e-4, warmup 1 epoch, Cosine), `character_dict_path` = `vi_dict.txt`, `num_workers` 2, **12 epoch = 47.484 bước** (đối chiếu `train.log`: bước cuối 47.484; best_epoch 11, val500 acc 0,842, norm_edit_dis 0,989), eval mỗi 3957 bước trên val500. Khởi tạo: `paddleocr_ft_init.py` từ `PP-OCRv6_small_rec_pretrained.pdparams` → `init.pdparams`. Danh sách: `paddleocr_ft_lists.py`. Chọn `best_accuracy` theo val500, xuất bằng `tools/export_model.py`. Trọng số suy luận sha256 `bdfa4430f21c6a4f7e06fbea840fc2b087ce4c566d86a49f0b57ec7a9be7956f` (không commit). Lệnh đầy đủ: README mục "Fine-tune PaddleOCR".

| | CER | WER | Exact |
|---|---|---|---|
| val (3518) | 0,00214 | 0,0103 | 0,9306 |
| test (3518) | 0,00246 | 0,0120 | 0,9156 |

**Giả thuyết (CHƯA KIỂM CHỨNG):** lần thất bại cục bộ dùng cùng họ config nhưng chỉ train 2 epoch (CER val300 0,66), còn bản Colab train 12 epoch — nguyên nhân có thể là số epoch chứ không phải config. Chưa chạy lại cục bộ 12 epoch để xác nhận; không khẳng định.

## 1. Dựng từ máy sạch

```bash
ROOT=$PWD
# môi trường (ghim phiên bản trong envs/paddle/requirements.txt; GPU CUDA 12.6)
uv venv envs/paddle --python 3.12
uv pip install --python envs/paddle/bin/python -r envs/paddle/requirements.txt \
  --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/ --index-strategy unsafe-best-match
# mã huấn luyện PaddleOCR đúng tag (work/ đã gitignore)
git clone --branch v3.8.0 --depth 1 https://github.com/PaddlePaddle/PaddleOCR work/PaddleOCR
mkdir -p work/ft
# trọng số tiền huấn luyện latin v5 mobile rec (~71 MB)
curl -L -o work/ft/latin_pretrained.pdparams \
  https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/latin_PP-OCRv5_mobile_rec_pretrained.pdparams
# danh sách huấn luyện từ splits/ (train.txt không chứa val/test), vi_dict.txt
python -m src.ocr.paddleocr_ft_lists --data my-docs/data/data --splits splits --out work/ft
# init: chép hàng CTC cho ký tự trùng từ điển latin v5 (157/248), ký tự mới ngẫu nhiên
cd work/PaddleOCR
PYTHONPATH=. $ROOT/envs/paddle/bin/python $ROOT/src/ocr/paddleocr_ft_init.py \
  ../ft/latin_pretrained.pdparams ../ft/vi_dict.txt ../ft/init_latin.pdparams ppocr/utils/dict/ppocrv5_latin_dict.txt
```

Cấu hình: `src/ocr/paddleocr_ft_latin.yml` (PPLCNetV3 0,95 + svtr, ảnh 48×1024, bs8, AMP O1, Adam + cosine). Đường dẫn trong yml tính từ `work/PaddleOCR` (`../ft/...`, `data_dir: ../../my-docs/data/data`).
Mỗi giai đoạn dùng cùng yml, chỉ đổi qua `-o`. Chạy **tách khỏi phiên** để không bị giết khi đóng terminal/timeout: `setsid nohup <lệnh> > log 2>&1 < /dev/null &`.

```bash
T="$ROOT/envs/paddle/bin/python tools/train.py -c $ROOT/src/ocr/paddleocr_ft_latin.yml"   # trong work/PaddleOCR, PYTHONPATH=.
# GĐ1: lr 2e-4, warmup 1 epoch, ~1,1 epoch (tôi dừng ở bước ~8500)       -> out_s1
$T -o Global.pretrained_model=../ft/init_latin Global.save_model_dir=../ft/out_s1
# GĐ2: tiếp từ GĐ1, lr 1e-4, không warmup, 1 epoch                      -> out_s2
$T -o Global.pretrained_model=../ft/out_s1/latest Global.save_model_dir=../ft/out_s2 \
   Global.epoch_num=1 Optimizer.lr.learning_rate=0.0001 Optimizer.lr.warmup_epoch=0
# GĐ3: tiếp từ best GĐ2, lr 8e-5, 1 epoch                                 -> out_s3
$T -o Global.pretrained_model=../ft/out_s2/best_accuracy Global.save_model_dir=../ft/out_s3 \
   Global.epoch_num=1 Optimizer.lr.learning_rate=0.00008 Optimizer.lr.warmup_epoch=0
# Hướng A: ghi đè 90 hàng CTC dấu chồng từ chữ gốc rồi train 1 epoch, lr 1,5e-4   -> out_sa
PYTHONPATH=. $ROOT/envs/paddle/bin/python $ROOT/src/ocr/paddleocr_ft_fixrows.py \
  ../ft/out_s3/latest.pdparams ../ft/vi_dict.txt ppocr/utils/dict/ppocrv5_latin_dict.txt ../ft/init_fix.pdparams
$T -o Global.pretrained_model=../ft/init_fix Global.save_model_dir=../ft/out_sa \
   Global.epoch_num=1 Optimizer.lr.learning_rate=0.00015 Optimizer.lr.warmup_epoch=0
# Hướng B: cắt dòng thành đoạn ~25 ký tự (+20.000 dòng nguyên), lr 1e-4        -> out_sb
cd $ROOT
python -m src.ocr.paddleocr_ft_segment my-docs/data/data work/ft/train_list.txt work/ft/seg work/ft/seg_list.txt 40000
shuf -n 20000 --random-source=<(yes) work/ft/train_list.txt > work/ft/full20k.txt
cat work/ft/seg_list.txt work/ft/full20k.txt | shuf --random-source=<(yes) > work/ft/train_seg_list.txt
cd work/PaddleOCR
$T -o Global.pretrained_model=../ft/out_sa/latest Global.save_model_dir=../ft/out_sb \
   Train.dataset.label_file_list=[../ft/train_seg_list.txt] Global.epoch_num=1 \
   Optimizer.lr.learning_rate=0.0001 Optimizer.lr.warmup_epoch=0 "Global.eval_batch_step=[0,500]"
```

(`paddleocr_ft_segment` chạy bằng `python` từ gốc repo, cần `PYTHONPATH=.` và opencv/numpy của `envs/paddle`.)
Eval val500 giữa chừng (`eval_batch_step`) ghi `latest` + `best_accuracy`; PaddleOCR không có lưu theo bước, nên muốn checkpoint thường xuyên thì giảm `eval_batch_step` (ví dụ `[0,500]`).

### Đo CER val300 qua benchmark (không đụng test)

```bash
src/ocr/paddleocr_ft_eval.sh work/ft/out_sa/latest 300     # 0 = đủ 3518 ảnh val
```
In `results/<run-id> {cer,...}` và sha256 checkpoint. Adapter `src/ocr/paddleocr_ft.py` đọc suy luận từ `PADDLE_FT_DIR`, tên mô hình từ `PADDLE_FT_NAME` (`latin_PP-OCRv5_mobile_rec`).

## 2. Kết quả (CER val300 qua benchmark)

| Cấu hình | CER val300 | Ghi chú |
|---|---|---|
| v6 small, 48×1536, bs16, 12 epoch (4,6 h) | 0,78 | config sai: neck/NRTR giữ kích thước medium → pretrained không nạp; từ điển v6 thiếu ~100 chữ Việt dấu chồng |
| v6 small, sửa config + init đầu CTC theo vi_dict, 2 epoch | 0,66 | vẫn không overfit nổi 320 ảnh (CER ~1,8) |
| latin v5, 48×1536, bs16 | — | tràn VRAM 6 GB, quá chậm, dừng |
| **latin v5, 48×1024, bs8** GĐ1 (~1,1 epoch) | 0,245 | bắt đầu học được |
| GĐ2 (+1 epoch, lr 1e-4) | 0,190 | |
| GĐ3 (+1 epoch, lr 8e-5) | 0,192 (best_accuracy 0,201) | bão hòa |
| Hướng A: ghi đè 90 hàng CTC dấu chồng + 1 epoch | 0,1907 | **không cải thiện** → hàng CTC ngẫu nhiên không phải nguyên nhân |
| Hướng B: train trên đoạn ~25 ký tự | đang chạy (xem handoff/coder/T-15.md) | val500 norm_edit_dis giữa chừng 0,84 → 0,76 (xấu đi) |

Lỗi điển hình của 0,19: lặp ký tự đầu từ ("ththật", "vừvừa"), chèn "—–-" thay khoảng trắng. Cắt ngắn đầu vào chưa cứu được ở thời điểm đo.

## 3. Chạy tiếp từ checkpoint thay vì từ đầu

Checkpoint tốt nhất hiện có (trên máy người dùng, **không commit**, người dùng tự đưa lên Drive):

| Tệp | Kích thước | sha256 | CER val300 |
|---|---|---|---|
| `work/ft/out_l1024d/latest.pdparams` (hướng A) | 69.394.833 B | `335f1fa972c9f915fe88cafa8136c6d855f844d3708454065eec65f5b1120fd5` | 0,1907 |
| `work/ft/init_latin.pdparams` (khởi đầu, từ latin pretrained) | ~68,6 MB | `f4d763989e7cebf927751ad6ffaa3ad4b71130a28e02ada0311144e254339734` | — |

Đặt tệp vào `work/ft/`, rồi `-o Global.pretrained_model=../ft/<tên không đuôi>` (chỉ nạp trọng số, optimizer khởi tạo lại; `Global.checkpoints=` mới resume cả optimizer, cần `.pdopt`).
Checkpoint hướng B sẽ được bổ sung vào handoff khi chạy xong.

## 4. Runbook Kaggle/Colab (Toàn)

- **Dữ liệu:** tạo dataset Kaggle chỉ gồm ảnh trong `splits/train.txt` (~63.300 ảnh, ~1,6 GB) + `labels.txt`, `vi_dict.txt`, `splits/`. **Không** đưa ảnh val/test lên. Val300 (đo qua benchmark) cần repo + 300 ảnh val đầu `splits/val.txt` — hoặc đo trên máy khác, chỉ cần gửi checkpoint về.
- **Máy:** T4 16 GB hoặc P100 16 GB. 16 GB cho phép bs lớn hơn (thử 32–64, ảnh 48×1024 giữ nguyên) hoặc medium/server rec (bs8 medium chạy 19,5 ips trên RTX 3050 ở 48×1536). Chưa đo thời gian trên T4: RTX 3050 6 GB ~12,6 ips → 1 epoch (63.319 ảnh) ≈ 83 phút; T4 kỳ vọng nhanh hơn 2–3 lần (ước tính).
- **Cài đặt:** `pip install -r envs/paddle/requirements.txt` (kèm `--extra-index-url` cu126; nếu image Kaggle CUDA khác, chọn gói paddle cu118/cu126 tương ứng), clone PaddleOCR tag v3.8.0 như trên, sửa `Train.loader.batch_size_per_card` bằng `-o` khi tăng bs (và lr tỉ lệ).
- **Timeout 9–12 h:** chạy bằng `setsid nohup`/notebook cell nền, đặt `Global.save_model_dir=/kaggle/working/out`; Kaggle giữ `/kaggle/working` sau phiên ("Save & Run All" hoặc commit version). Dùng `eval_batch_step=[0,1000]` để `latest` được ghi mỗi 1000 bước; sau timeout tải `latest.pdparams`, rồi phiên mới `-o Global.pretrained_model=<đường dẫn>`.
- **Tải về:** tải `latest.pdparams` + `best_accuracy.pdparams` + `train.log` từ Output; đưa checkpoint vào `work/ft/` trên máy chấm và chạy `src/ocr/paddleocr_ft_eval.sh`.

## 5. Gợi ý cho người train lại

1. GPU lớn hơn → bs lớn hơn; giữ 48×1024 (1536 làm chậm và lightsvtr attention tốn bộ nhớ). Thử `medium`/server rec nếu vừa.
2. Bão hòa quanh 0,19 qua 3 giai đoạn: tăng capacity (medium/server), hoặc train dài hơn với aug nhẹ; đừng lặp lại lr nhỏ.
3. Tiêu chí dừng: CER val300 < 0,13 qua `paddleocr_ft_eval.sh`, rồi đo đủ val (`... 0`).
4. Báo kết quả: CER val300 (và val đủ), sha256 checkpoint, `train.log`, lệnh đã dùng.
