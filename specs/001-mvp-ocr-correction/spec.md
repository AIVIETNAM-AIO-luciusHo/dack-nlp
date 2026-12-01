# Feature Specification: MVP — OCR (không finetune) + sửa lỗi bằng luật

**Feature**: `001-mvp-ocr-correction` · **Created**: 2026-12-01 · **Status**: Active
**Nguồn đề**: `my-docs/Detai.docx` · **Hợp đồng chung**: `plan.md` · **Nghiệm thu từng task**: issue GitHub cùng ID

## Bối cảnh
Đồ án yêu cầu hệ thống ảnh → OCR → sửa lỗi dấu và bảng CER gồm 6 dòng. MVP làm 3 dòng đầu không cần finetune: PaddleOCR gốc, VietOCR, OCR tốt nhất + sửa bằng luật. Các dòng còn lại (PaddleOCR fine-tune, DeepSeek-OCR, sửa bằng LLM) thuộc feature sau.

## User stories

### US1 — Đo được chất lượng OCR có sẵn (P1)
Là nhóm làm đồ án, tôi chạy PaddleOCR gốc và VietOCR trên tập val/test đã chia cố định và nhận CER/WER/exact-match có thể tái lập.
**Chấp nhận**
1. Cho `splits/test.txt`, `benchmark/run.py --model vietocr --split test` ghi `results/<run-id>/` đủ 3 file và `meta.json` có phiên bản trọng số.
2. Cho mô hình giả trả nhãn đúng, CER = 0.
3. `splits/` không giao nhau; nhãn trùng nằm cùng một tập.

### US2 — Sửa dấu bằng luật + tần suất (P2)
Là người dùng, tôi đưa văn bản OCR sai dấu vào `correct()` và nhận văn bản đúng hơn, mà văn bản vốn đúng không bị hỏng.
**Chấp nhận**
1. CER val của "OCR tốt nhất + sửa" thấp hơn CER val của OCR đó khi không sửa.
2. `correct(nhãn_đúng)` gần như không đổi (tỉ lệ thay đổi được báo cáo).
3. Giữ nguyên dấu câu, chữ số, hoa/thường; idempotent.

### US3 — Chạy đầu-cuối và điền bảng (P3)
Là giảng viên chấm, tôi chạy `python -m src.pipeline <ảnh dòng>` ra văn bản, và đọc `results/MVP_TABLE.md` có CER trên test của 3 dòng.
**Chấp nhận**
1. Pipeline dùng OCR có CER val thấp nhất rồi `correct`.
2. README có lệnh tái lập từng dòng của bảng.
3. Kiểm tra rò rỉ: test ∩ train = ∅ theo hash split.

## Yêu cầu chức năng
- **FR-01** Chia train/val/test = 90/5/5, seed 42, commit `splits/*.txt` (US1).
- **FR-02** Chỉ số CER (corpus), WER, exact-match trên NFC (US1).
- **FR-03** Adapter OCR theo hợp đồng `Model.predict` cho PaddleOCR gốc và VietOCR, chế độ chỉ nhận dạng (US1).
- **FR-04** `correct()` luật + tần suất, xây từ `vi_syllables.txt` và `vi_corpus.txt`, không đọc test (US2).
- **FR-05** CLI pipeline và `MVP_TABLE.md` (US3).

## Tiêu chí thành công
- **SC-01** Bảng MVP có đủ 3 dòng CER trên test, mỗi dòng có Result card.
- **SC-02** Người ngoài chạy lại theo README ra cùng CER (sai lệch do GPU không quá ±0,1 điểm phần trăm CER).
- **SC-03** 50 mẫu tái chạy ngẫu nhiên mỗi dòng khớp `predictions.csv`.

## Ngoài phạm vi (feature sau)
Fine-tune PaddleOCR, DeepSeek-OCR, sửa lỗi bằng LLM, tách dòng từ ảnh trang, báo cáo/demo.

## Câu hỏi mở (leader theo dõi)
- "PaddleOCRv6" có tồn tại không (T-06 xác minh).
- Hạn nộp chưa biết.
