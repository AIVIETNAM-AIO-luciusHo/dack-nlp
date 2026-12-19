# Fine-tune PaddleOCR trên Google Colab Pro (T-15 / T-15b, #47 #73)

Hướng dẫn chạy **tiếp** fine-tune PaddleOCR rec trên Colab Pro khi máy 6 GB không đủ. Đọc kèm `docs/research/paddleocr-finetune.md` (lịch sử, bảng CER, lệnh từ máy sạch). Tài liệu này chỉ thêm phần Colab.

**Trạng thái xuất phát:** CER val300 tốt nhất = **0,1907** (checkpoint A, sha256 `335f1fa9…0fd5`), bản gốc = 0,1328 (đủ val). Mục tiêu: CER val300 < 0,13 qua `src/ocr/paddleocr_ft_eval.sh`, rồi đo đủ val 3518 ảnh. **Không đụng test.**

## 0. Việc làm ở máy người có dữ liệu (Lực) — 1 lần

Gói dữ liệu đã dựng sẵn ở `D:\LUC\dack-nlp-colab\` (WSL: `/mnt/d/LUC/dack-nlp-colab/`):

| Tệp | Nội dung |
|---|---|
| `colab_images.tar` (~1,4 GB) | ảnh `images/*.jpg` của `splits/train.txt` + 500 ảnh val đầu (để eval giữa chừng). **Không có ảnh test.** |
| `colab_bundle_small.tar` | `train_list.txt`, `val500_list.txt`, `vi_dict.txt`, `ckpt_A_latest.pdparams` (69.394.833 B) |

Tải cả hai lên Google Drive, thư mục `MyDrive/dack-nlp/`. Không đưa nhãn/ảnh test, API key hay token vào đó.

## 1. Mở Colab

1. Notebook mới → **Runtime → Change runtime type → GPU** (T4 hoặc L4; A100 nếu còn compute units, nhanh hơn nhưng tốn units).
2. Tắt chế độ tiết kiệm: giữ tab mở. Gói Pro chỉ chạy được khi tab còn mở và còn units; chạy nền khi đóng tab là tính năng gói cao hơn (kiểm tra lại trên trang gói của Google). Vì vậy **lưu checkpoint lên Drive thường xuyên** (bước 4).

## 2. Cài đặt (mỗi phiên, ~5 phút)

```python
from google.colab import drive; drive.mount('/content/drive')
```
```bash
%%bash
set -e
cd /content
git clone https://github.com/AIVIETNAM-AIO-luciusHo/dack-nlp.git && cd dack-nlp
mkdir -p my-docs/data/data work/ft
# copy về đĩa cục bộ rồi giải nén (đọc ảnh trực tiếp từ Drive rất chậm)
cp /content/drive/MyDrive/dack-nlp/colab_images.tar /content/drive/MyDrive/dack-nlp/colab_bundle_small.tar /content/
tar xf /content/colab_images.tar -C my-docs/data/data
tar xf /content/colab_bundle_small.tar -C work/ft
sha256sum work/ft/ckpt_A_latest.pdparams     # phải bắt đầu 335f1fa972c9f915…
git clone --branch v3.8.0 --depth 1 https://github.com/PaddlePaddle/PaddleOCR work/PaddleOCR
pip install -q paddlepaddle-gpu==3.3.1 --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/
pip install -q paddleocr==3.8.0 paddlex==3.8.0 numpy==2.3.5
python -c "import paddle; paddle.utils.run_check()"
```

Nếu `paddlepaddle-gpu` cu126 không cài/không chạy với CUDA của image Colab, đổi sang `cu118`/`cu129` ở URL (mục "stable" của paddlepaddle.org.cn). Chưa thử trên Colab — nếu lỗi, ghi lại thông báo lỗi vào #73.

## 3. Chạy huấn luyện (tách khỏi cell để không chặn notebook)

Config dùng `src/ocr/paddleocr_ft_latin.yml` (ảnh 48×1024, từ điển `vi_dict.txt`). Nó trỏ `../ft/...` và `../../my-docs/data/data` tính từ `work/PaddleOCR` — đúng với cấu trúc ở bước 2. Danh sách train mặc định trong yml là `../ft/train_list.txt`, val là `../ft/val500_list.txt`: kiểm bằng `grep -n label_file -A1 src/ocr/paddleocr_ft_latin.yml` trước khi chạy.

**Thí nghiệm 1 — cùng mô hình, batch lớn (rẻ nhất, chạy trước).** T4/L4 16–24 GB chạy được bs32 ở 48×1024. Checkpoint A đã hội tụ (các giai đoạn cuối dùng lr 8e-5–1e-4), nên lr giữ ở 1e-4–2e-4, không đặt cao hơn.

```bash
%%bash
cd /content/dack-nlp/work/PaddleOCR && export PYTHONPATH=.
nohup python tools/train.py -c /content/dack-nlp/src/ocr/paddleocr_ft_latin.yml \
  -o Global.pretrained_model=../ft/ckpt_A_latest Global.save_model_dir=/content/out1 \
     Global.epoch_num=3 Train.loader.batch_size_per_card=32 Train.loader.num_workers=2 \
     Optimizer.lr.learning_rate=0.00015 Optimizer.lr.warmup_epoch=0 \
     "Global.eval_batch_step=[0,500]" \
  > /content/train1.log 2>&1 &
echo started
```

- `ckpt_A_latest` là tên **không đuôi** (Paddle tự thêm `.pdparams`).
- `num_workers=2` vì Colab chỉ có ~2 vCPU (yml mặc định 6). Nếu `ips` thấp mà GPU rảnh, nút cổ chai là đọc ảnh.
- Nếu hết VRAM: giảm bs (24, 16), lr giữ hoặc giảm nhẹ.
- Theo dõi: `!tail -n 3 /content/train1.log` (xem `norm_edit_dis`, `acc`; tốc độ `ips`).

**Thí nghiệm 2 — tăng sức chứa mô hình (chỉ khi TN1 bão hòa ở ≈0,19).** Lịch sử: 3 giai đoạn liền ở mô hình mobile đều dừng ≈0,19, nên nghẽn có thể là dung lượng. Hai hướng *chưa kiểm chứng*:
- `PP-OCRv5_server_rec` (SVTR_HGNet, cùng họ với PaddleOCR gốc đang đo 0,1328) — cần viết config mới + khởi tạo đầu CTC theo `vi_dict.txt` bằng `src/ocr/paddleocr_ft_init.py` (hiện chỉ hỗ trợ latin mobile). Công việc của coder/Toàn, không có sẵn lệnh.
- Kéo dài TN1 đến 6–8 epoch với lr cosine (rẻ nhưng lịch sử cho thấy lợi ích thấp).

Quyết định giữa hai hướng sau khi có kết quả TN1; nhờ coder viết config nếu chọn server rec.

## 4. Lưu checkpoint về Drive (bắt buộc, vì phiên có thể bị ngắt)

Chạy trong một cell riêng (hoặc `while true` ở cell phụ), ví dụ mỗi 10 phút:

```bash
%%bash
mkdir -p /content/drive/MyDrive/dack-nlp/out1
cp -u /content/out1/latest.pdparams /content/out1/best_accuracy.pdparams /content/train1.log /content/drive/MyDrive/dack-nlp/out1/ 2>/dev/null
ls -la /content/drive/MyDrive/dack-nlp/out1
```

Khi phiên bị ngắt, mở lại, làm lại bước 2, và tiếp tục với `Global.pretrained_model=<đường dẫn latest trên Drive không đuôi>` (chỉ nạp trọng số; optimizer khởi tạo lại, chấp nhận được).

## 5. Đo kết quả (không cần GPU lớn)

Gửi `latest.pdparams` + `best_accuracy.pdparams` + `train.log` (qua Drive) cho Lực. Lực đặt vào `work/ft/<tên>/` và chạy trên máy mình (RTX 3050 đo được):

```bash
src/ocr/paddleocr_ft_eval.sh work/ft/<tên>/latest 300    # val300; sau đó 0 = đủ 3518 ảnh val
```
Số trong `norm_edit_dis` lúc eval giữa chừng **không** bằng CER (0,77 ứng CER ≈ 0,23 ở GĐ1); chỉ CER qua benchmark mới được báo.

## 6. Báo cáo kết quả (bắt buộc ghi vào #73)

- CER val300 (và val đủ nếu có), lệnh `-o ...` đã dùng, GPU, số bước/epoch, `ips`;
- sha256 checkpoint (`sha256sum latest.pdparams`);
- `train.log` (đính kèm hoặc đường dẫn Drive);
- **Điểm dừng:** CER val300 < 0,13 → báo ngay để coder viết adapter + PR "Closes #47"; hoặc TN1 hai lần đo liên tiếp không giảm dưới ≈0,19 và TN2 không khả thi trong thời gian còn lại → báo "không đạt" kèm bảng. Khi đó hàng "PaddleOCR fine-tune" trong báo cáo ghi trung thực số tốt nhất và bản gốc vẫn là hàng so sánh.

## 7. Chi phí/thời gian (ước tính, chưa đo trên Colab)

RTX 3050 6 GB ≈ 12,6 ips ở bs8 → 1 epoch (63.319 ảnh) ≈ 83 phút. T4/L4 kỳ vọng nhanh hơn vài lần với bs32 (≈ 25–40 phút/epoch). Tốc độ thật có ở dòng `ips` trong log sau vài trăm bước; hãy ghi lại để ước lượng epoch còn lại. Colab Pro cấp số compute units hữu hạn mỗi tháng; GPU mạnh hơn trừ nhanh hơn.
