# dack-nlp Constitution

Đồ án cuối kỳ "Đọc sách tiếng Việt: từ ảnh ra văn bản đúng" (OCR → sửa lỗi dấu). Giữ file này **dưới một trang**: nó được nạp ở mọi phiên.

## Nguyên tắc

### I. Tái lập được
Mọi con số trong báo cáo phải sinh lại được từ một lệnh. Mỗi lần chạy lưu `results/<run-id>/` gồm `meta.json` (mô hình + phiên bản/hash trọng số, lệnh, commit, seed, hash file split, phần cứng), `metrics.json`, `predictions.csv`. Thiếu `meta.json` thì số liệu không được tính.

### II. Tập test là của bảng cuối
Chia dữ liệu một lần (seed cố định, nhãn trùng cùng một tập), commit danh sách split. Chọn mô hình/chỉnh tham số **chỉ trên train/val**. Test chỉ dùng để điền bảng kết quả; không chỉnh bất cứ thứ gì dựa trên test.

### III. Hợp đồng giao diện, tách OCR khỏi sửa lỗi
OCR: `Model.predict(paths) -> list[str]`. Sửa lỗi: `correct(text) -> str`, hàm thuần. Hai bước thay thế được độc lập để đo từng dòng của bảng kết quả.

### IV. Dữ liệu và trọng số không vào git, không vào ngữ cảnh
`my-docs/`, `work/`, `*.pt/*.pth/*.onnx` không commit. Không đưa dữ liệu thô (ảnh, `labels.txt`, `vi_corpus.txt`) vào ngữ cảnh của agent; chỉ đọc số liệu tóm tắt.

### V. Đơn giản, đo trước khi tối ưu
Làm baseline chạy được rồi mới cải tiến. Không thêm thư viện hay tầng trừu tượng khi chưa có số liệu chứng minh cần.

## Ràng buộc kỹ thuật
- Python 3.12; mỗi mô hình OCR một môi trường riêng (`envs/<tên>/`). Một GPU RTX 3050 6 GB dùng chung, một job GPU tại một thời điểm.
- Chỉ số: CER mức corpus trên văn bản chuẩn hóa Unicode NFC; báo kèm WER và exact-match.
- Chạy cục bộ/offline-first; văn bản giao diện và tài liệu viết tiếng Việt.

## Quy trình
- Làm việc qua PR vào `main`: CI xanh + code owner duyệt (CODEOWNERS, Ruleset). Issue có `Blocked by`: chưa đóng hết phụ thuộc thì không nhận.
- Ba phiên Claude độc lập (leader, coder, tester) phối hợp qua `PLAN.md` và `handoff/`; xem `CLAUDE.md`.

## Governance
Hiến pháp này thắng các tài liệu khác khi mâu thuẫn. Chỉ leader (Lực) được sửa, kèm một dòng lý do trong PR.

**Version**: 1.0.0 | **Ratified**: 2026-12-01 | **Last Amended**: 2026-12-01
