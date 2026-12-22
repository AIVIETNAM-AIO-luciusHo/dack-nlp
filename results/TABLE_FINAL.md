# Bảng cuối trên TEST

| Hệ thống | CER | WER | Exact | n | s/ảnh | Nguồn |
|---|---|---|---|---|---|---|
| PaddleOCR gốc | 0.1345 | 0.5335 | 0.0338 | 3518 | 0.025 | `results/paddleocr_orig-test-20261206-215646` |
| PaddleOCR gốc + luật (đối chứng) | 0.1241 | 0.4792 | 0.0441 | 3518 | — | `results/paddleocr_orig-test-20261206-215646` + correct({"min_count":2,"lam":1.5,"margin":14.0}) |
| VietOCR gốc | 0.0376 | 0.1247 | 0.3877 | 3518 | 0.088 | `results/vietocr-test-20261207-221055` |
| VietOCR fine-tune | 0.0033 | 0.0156 | 0.8971 | 3518 | 0.486 | `results/vietocr_ft-test-20261209-225913` |
| DeepSeek-OCR | 0.0677 | 0.1318 | 0.3584 | 3518 | 0.968 | `results/deepseek-ocr-test-20261210-233902` |
| PaddleOCR fine-tune (OCR tốt nhất) | 0.0025 | 0.0120 | 0.9156 | 3518 | 0.010 | `results/paddleocr_ft-test-20261219-234630` |
| PaddleOCR fine-tune + luật (PARAMS no-op) | 0.0025 | 0.0120 | 0.9156 | 3518 | — | `results/paddleocr_ft-test-20261219-234630` + correct(PARAMS) |
| OCR tốt nhất + LLM | — | — | — | — | — | không có số: chưa có (chờ #57) |

Tham số `correct()` mặc định (chốt trên val: {'min_count': 0, 'lam': 1.0, 'margin': 1000000000.0}). Mỗi dòng đúng một run test, không chỉnh theo test.

## Kiểm tra rò rỉ
- test ∩ train (đường dẫn ảnh): 0; test ∩ val: 0
- test ∩ train (nội dung nhãn trùng nguyên văn): 0
- sha256 splits/test.txt = 5fb895bf799f2998…; khớp meta.json của các run test: True
- corpus: 2357 dòng trùng nhãn val/test; rules.build đã loại 2357 dòng → khớp: True
- kết luận: ĐẠT

## Kiểm tra số
- CER tính lại từ `predictions.csv` khớp `metrics.json` (sai số < 1e-9) ở mọi dòng run gốc (`final_table` dừng với lỗi nếu lệch); dòng "+ luật" tính trực tiếp từ `predictions.csv` bằng `correct()`.
- Luật trên PaddleOCR gốc: CER 13.45% → 12.41% (WER 53.35% → 47.92%, exact 3.38% → 4.41%), tham số `{"min_count":2,"lam":1.5,"margin":14.0}` chọn trên val.
- Luật trên PaddleOCR fine-tune: không đổi (PARAMS hiện là no-op), bằng đúng dòng OCR.
- Dòng DeepSeek-OCR chạy trên Kaggle: chỉ kiểm lại từ `predictions.csv`, không tái chạy cục bộ.

## Tái chạy 50 mẫu (benchmark/recheck.py, seed 13)
| Dòng | Kết quả |
|---|---|
| PaddleOCR gốc | 42/50 khớp (8 lệch 1 ký tự dấu do GPU/padding) |
| VietOCR gốc | 50/50 (cả bản + luật) |
| VietOCR fine-tune | 50/50 |
| PaddleOCR fine-tune | 50/50 (test, 2026-12-22; val 50/50 trước đó) |
| DeepSeek-OCR | chưa tái chạy (Kaggle) |
| PaddleOCR gốc + luật | chưa recheck riêng (luật thuần hàm, tất định) |
| + LLM | chưa có (chờ #57) |
