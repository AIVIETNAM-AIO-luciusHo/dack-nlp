# dack-nlp — Đọc sách tiếng Việt: từ ảnh ra văn bản đúng

Đồ án cuối kỳ: ảnh dòng chữ → OCR → sửa lỗi dấu, đo CER trên tập test tự chia.
Quy trình làm việc: [docs/WORKFLOW.md](docs/WORKFLOW.md). Đặc tả MVP: [specs/001-mvp-ocr-correction](specs/001-mvp-ocr-correction).


## Thành viên nhóm 
 Họ và tên | MSSV | Email sinh viên |
| --- | --- | --- | 
| **Hồ Văn Lực** | `24120374` | 24120374@student.hcmus.edu.vn | 
| **Vũ Minh Quang** | `24120128` | 24120128@student.hcmus.edu.vn |
| **Mạnh Trọng Kiên** | `22120167` | 22120167@student.hcmus.edu.vn | 
| **Phạm Đức Toàn** | `24120467` | 24120467@student.hcmus.edu.vn | 


---

## Dựng môi trường (Python 3.12)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest            # chạy test (CPU)
bash scripts/repo_guard.sh   # kiểm tra không có dữ liệu/trọng số trong git
```
Mỗi mô hình OCR có môi trường riêng `envs/<tên>/` (gói nặng xung đột nhau); lệnh dựng nằm đầu `envs/<tên>/requirements.txt`. Cần GPU NVIDIA, wheel CUDA 12.6.
```bash
# PaddleOCR (PP-OCRv6)
uv venv envs/paddle --python 3.12
uv pip install --python envs/paddle/bin/python -r envs/paddle/requirements.txt \
  --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/ --index-strategy unsafe-best-match
# VietOCR
uv venv envs/vietocr --python 3.12
uv pip install --python envs/vietocr/bin/python -r envs/vietocr/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
```

**VietOCR trên máy sạch:** config đã nằm trong repo (`src/ocr/vietocr_cfg/`), nhưng trọng số vẫn tải từ `vocr.vn` (chứng chỉ TLS hết hạn, không tắt kiểm tra). Hãy đặt sẵn file trọng số vgg_transformer tại `/tmp/vgg_transformer.pth` (sha256 `380512193a8b6cbf6fad80deacdc9b6939d10d473d199892fc6408d13775ea59`) để thư viện bỏ qua bước tải; copy từ máy đã có cache.

## Cấu trúc
`src/{data,eval,ocr,correct}` mã nguồn · `benchmark/` chạy đo · `tests/` · `splits/` danh sách chia dữ liệu · `results/` kết quả từng lần chạy.

Dữ liệu (`my-docs/`) và trọng số không đưa vào git.

## Tái lập kết quả
Dữ liệu giải nén ở `my-docs/data/data/` (không có trong git). Chạy từ thư mục gốc repo:
```bash
PYTHONPATH=. envs/paddle/bin/python  -m benchmark.run --model paddleocr_orig --split test
PYTHONPATH=. envs/vietocr/bin/python -m benchmark.run --model vietocr        --split test
python -m src.pipeline <ảnh dòng> --ocr vietocr     # OCR + sửa dấu (chạy bằng python của env mô hình)
```
Mỗi lần chạy ghi `results/<run-id>/{meta,metrics,predictions}`. Tham số chọn trên **val**, số báo cáo trên **test**. Chỉ một job GPU tại một thời điểm (RTX 3050 6 GB).

| Mô hình | Sửa dấu | CER test | WER test | Lệnh |
|---|---|---|---|---|
| PaddleOCR PP-OCRv6 gốc | không | | | |
| PaddleOCR PP-OCRv6 gốc | luật+tần suất | | | |
| VietOCR vgg_transformer | không | | | |
| VietOCR vgg_transformer | luật+tần suất | | | |

(Bảng và lệnh chính xác điền khi T-13 xong, đúng lệnh tester đã chạy.)
