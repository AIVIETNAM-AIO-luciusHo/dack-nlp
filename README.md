# dack-nlp — Đọc sách tiếng Việt: từ ảnh ra văn bản đúng

Đồ án cuối kỳ: ảnh dòng chữ → OCR → sửa lỗi dấu, đo CER trên tập test tự chia.
Quy trình làm việc: [docs/WORKFLOW.md](docs/WORKFLOW.md). Đặc tả MVP: [specs/001-mvp-ocr-correction](specs/001-mvp-ocr-correction).

## Dựng môi trường (Python 3.12)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest            # chạy test (CPU)
bash scripts/repo_guard.sh   # kiểm tra không có dữ liệu/trọng số trong git
```
Mô hình OCR dùng môi trường riêng `envs/<tên>/` (xem README của từng mô hình khi có).

## Cấu trúc
`src/{data,eval,ocr,correct}` mã nguồn · `benchmark/` chạy đo · `tests/` · `splits/` danh sách chia dữ liệu · `results/` kết quả từng lần chạy.

Dữ liệu (`my-docs/`) và trọng số không đưa vào git.

## Tái lập kết quả
Lệnh tái lập từng dòng của bảng sẽ được bổ sung ở T-14.
