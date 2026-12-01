# Tasks: MVP — OCR + sửa lỗi bằng luật

**Spec**: [spec.md](./spec.md) · **Plan**: [plan.md](./plan.md)
**Nguồn điều phối**: `PLAN.md` §5 giữ mô tả nghiệm thu đầy đủ; file này giữ cấu trúc phụ thuộc theo định dạng Spec Kit. Hai bên dùng cùng ID `T-xx`. Nếu mâu thuẫn, **PLAN.md thắng** cho đến khi leader đồng bộ.

Định dạng: `[ID] [P] [Story] Việc — đường dẫn` · `owner` · `Blocked by`. `[P]` = làm song song được. Xong task: viết `handoff/<role>/<ID>.md`.

## Phase 1 — Nền tảng
- [ ] T-01 [P] Khung dự án, `.venv/`, `requirements.txt`, `requirements-ci.txt` (CPU, không paddle/torch), `.gitignore`, README khung — `src/`, `envs/` · coder · —
- [ ] T-02 Kiểm tra dữ liệu → `work/audit/audit.md` · coder · T-01
- [ ] T-03 Chia split cố định → `splits/*.txt`, `src/data/split.py` · coder · T-02
- [ ] T-04 [P] Chỉ số CER/WER/exact + test → `src/eval/metrics.py`, `tests/test_metrics.py` · tester · T-01

## Phase 2 — US1: Đo OCR có sẵn (P1)
- [ ] T-05 [US1] Harness `benchmark/run.py` + `tests/test_harness.py` · tester · T-03, T-04
- [ ] T-06 [P] [US1] Adapter PaddleOCR gốc, xác minh "v6" — `src/ocr/paddleocr_orig.py`, `envs/paddle/` · coder · T-01
- [ ] T-07 [P] [US1] Adapter VietOCR — `src/ocr/vietocr.py`, `envs/vietocr/` · coder · T-01
- [ ] T-08 [US1] Chạy 2 mô hình trên val + test → `results/` · tester · T-05, T-06, T-07

## Phase 3 — US2: Sửa lỗi bằng luật (P2)
- [ ] T-09 [P] [US2] `src/correct/rules.py` (từ vựng + tần suất + bigram) · coder · T-01
- [ ] T-10 [US2] Chỉnh tham số trên dự đoán val của OCR tốt nhất · coder · T-08, T-09
- [ ] T-11 [US2] `tests/test_correct.py` + đo CER val trước/sau + 30 ví dụ sai · tester · T-08, T-09

## Phase 4 — US3: Đầu-cuối + bảng (P3)
- [ ] T-12 [US3] `src/pipeline.py` + CLI · coder · T-08, T-10
- [ ] T-13 [US3] `results/MVP_TABLE.md` trên test + kiểm tra rò rỉ + tái chạy 50 mẫu · tester · T-11, T-12
- [ ] T-14 [US3] README tái lập · coder · T-13

## Gate MVP (leader)
SC-01, SC-02, SC-03 trong spec.md đều đạt → leader đóng feature này và mở `002-…` cho giai đoạn 2.

## Song song
T-04 ∥ T-02→T-03; T-06 ∥ T-07 ∥ T-09 (chỉ cần T-01).
