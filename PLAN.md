# PLAN.md — Giai đoạn MVP

> Do **nlp-leader** viết và là người duy nhất sửa file này. **nlp-coder** và **nlp-tester** đọc file này rồi tự làm, **không chờ người dùng**.
> Giao thức 3 phiên (độc lập, không phải subagent) nằm ở `CLAUDE.md`. Cập nhật lần cuối: 2026-12-01.
> MVP cũng được mô tả theo Spec Kit tại `specs/001-mvp-ocr-correction/` (spec, plan, tasks, **cùng ID T-xx**). File này giữ nghiệm thu chi tiết và **thắng khi mâu thuẫn**; leader giữ hai bên đồng bộ.

## 1. Đề bài thật (nguồn: `my-docs/Detai.docx`)

Đồ án cuối kỳ **"Đọc sách tiếng Việt: từ ảnh ra văn bản đúng"** — ảnh trang sách → OCR → sửa lỗi chính tả/dấu → văn bản đúng.

| Yêu cầu | Nội dung | Điểm |
|---|---|---|
| Đọc ảnh | PaddleOCRv6 gốc; fine-tune PaddleOCRv6 trên train; so với VietOCR và DeepSeek-OCR | 35% |
| Sửa lỗi | Sửa dấu bằng (a) luật + tần suất (`vi_syllables.txt`, `vi_corpus.txt`), (b) LLM DeepSeek | 35% |
| Báo cáo + demo | PDF 5–6 trang; demo 10 phút chụp một trang sách chạy ra văn bản | 30% |

Bảng kết quả cuối (CER trên test): PaddleOCRv6 gốc · PaddleOCRv6 fine-tune · VietOCR · DeepSeek-OCR · OCR tốt nhất + luật · OCR tốt nhất + LLM. Nộp: code + `README.md` có lệnh chạy lại kết quả.

## 2. Phạm vi MVP (kế hoạch này)

MVP = **pipeline đầu-cuối chạy được với các mô hình không finetune + bộ sửa lỗi bằng luật**, và 3/6 dòng của bảng kết quả.

| Dòng bảng | MVP | Ghi chú |
|---|---|---|
| PaddleOCRv6 gốc | ✅ | |
| VietOCR | ✅ | |
| OCR tốt nhất + sửa bằng luật | ✅ | |
| PaddleOCRv6 fine-tune | ⏳ Giai đoạn 2 | tốn GPU, lập kế hoạch sau Gate MVP |
| DeepSeek-OCR | ⏳ Giai đoạn 2 | mô hình lớn, GPU chỉ 6 GB |
| OCR tốt nhất + sửa bằng LLM | ⏳ Giai đoạn 2 | |

**Gate MVP** (leader xác nhận): `results/MVP_TABLE.md` có 3 dòng trên **tập test**, `python -m src.pipeline <ảnh>` chạy ra văn bản, README ghi lệnh tái lập.

## 3. Hợp đồng chung

**Dữ liệu** (chỉ đọc, không sửa): `my-docs/data/data/` — `images/` (**70.355 ảnh, tất cả có nhãn**), `labels.txt` (`images/<id>.jpg<TAB>text`), `vi_dict.txt`, `vi_corpus.txt` (~884k dòng), `vi_syllables.txt` (`âm tiết<TAB>số lần`). Bỏ qua mọi `*:Zone.Identifier`.

**Phần cứng:** 1 GPU RTX 3050 6 GB dùng chung. Trước khi chạy GPU, kiểm tra `handoff/GPU.lock`: nếu tồn tại thì **đợi/làm việc khác**; nếu không thì tạo file đó (ghi `role task-id`), xóa ngay khi xong. Không chạy 2 job GPU cùng lúc.

**Môi trường:** mỗi mô hình có venv riêng `envs/<tên>/` (Paddle, PyTorch dễ xung đột). Python hệ thống 3.12. Môi trường dùng chung cho dữ liệu/metric: `.venv/`.

**Chia dữ liệu (T-03 tạo, bất biến sau đó):** seed 42, **train 90% / val 5% / test 5%**, các dòng có **nhãn trùng nhau xếp cùng một tập** để không rò rỉ. Lưu `splits/{train,val,test}.txt` (mỗi dòng một đường dẫn ảnh tương đối) và **commit**. Val dùng để chọn mô hình/chỉnh tham số; **test chỉ để điền bảng cuối, không dùng để chỉnh bất cứ thứ gì**.

**Chỉ số:** CER mức **corpus** = Σ khoảng cách sửa (Levenshtein theo ký tự) ÷ Σ độ dài nhãn. Cả nhãn và dự đoán chuẩn hóa **Unicode NFC** trước khi đo, không đổi hoa/thường, không bỏ dấu câu. Báo kèm WER (theo từ tách bằng khoảng trắng) và tỉ lệ khớp tuyệt đối.

**Giao diện mô hình OCR** (để coder viết adapter song song với tester viết harness): file `src/ocr/<tên>.py` có
```python
class Model:
    name: str
    def __init__(self): ...                       # nạp mô hình, tự quản lý thiết bị
    def predict(self, paths: list[str]) -> list[str]: ...   # cùng độ dài, thứ tự với paths
```
Chạy ở chế độ **chỉ nhận dạng** (ảnh đã là dòng chữ) — tắt phát hiện vùng chữ.

**Giao diện bộ sửa lỗi:** `src/correct/<tên>.py` có `def correct(text: str) -> str` (thuần hàm, không đọc test).

**Kết quả thí nghiệm** lưu `results/<run-id>/`: `meta.json` (mô hình + **phiên bản/hash trọng số**, lệnh chạy, commit/ngày, seed, hash file split, phần cứng), `metrics.json` (CER, WER, exact-match, thời gian/ảnh, số ảnh lỗi), `predictions.csv` (`path,label,prediction`). Thiếu `meta.json` = không tính.

**Phân quyền đường dẫn** (mỗi phiên chỉ sửa phần của mình):

| Coder | Tester |
|---|---|
| `src/ocr/`, `src/correct/`, `src/pipeline.py`, `src/data/`, `envs/` (chỉ `requirements`), `splits/`, `README.md`, `.gitignore` | `src/eval/`, `tests/`, `benchmark/`, `results/` |

Không `git commit/push/checkout` — leader/người dùng lo. Nếu cần ngoài phạm vi, ghi `handoff/<role>/QUESTIONS.md` và chuyển sang task kế.

## 4. Quy ước bàn giao

- Xong task nào: viết `handoff/<role>/<ID>.md` theo `handoff/TEMPLATE.md` (có dòng `status: done|blocked|partial`). Chỉ dán tóm tắt, **không dán dữ liệu thô**.
- Task **sẵn sàng** khi mọi mã trong cột *Blocked by* có file bàn giao với `status: done`. Chọn task sẵn sàng có số nhỏ nhất của role mình; không có thì kiểm tra lại sau khi xong việc khác, hết việc thì ghi `handoff/<role>/IDLE.md` rồi dừng.
- Kẹt: ghi `handoff/<role>/QUESTIONS.md` (ID, vấn đề, bạn đã thử gì), làm task khác. Không tự đổi kế hoạch, hợp đồng §3, hay phạm vi.
- Lỗi mô hình/thư viện: ghi nguyên văn lỗi; đừng chỉnh tham số "cho đẹp số".

## 5. Danh sách task

| ID | Role | Việc | Blocked by | Đầu ra |
|---|---|---|---|---|
| **T-01** | coder | Khung dự án: `.venv/` + `requirements.txt` (pillow, numpy, pytest…) + `requirements-ci.txt` (bản CPU nhẹ cho CI: không paddle/torch, chỉ thứ cần để chạy `tests/`), thư mục `src/ocr`, `src/correct`, `src/data`, `.gitignore` bổ sung (`my-docs/`, `work/`, `envs/*/` venv, `*.pt`, `*.pth`), README khung | — | `handoff/coder/T-01.md` |
| **T-02** | coder | Kiểm tra dữ liệu: nhãn↔ảnh khớp, ảnh hỏng/kích thước (min/median/max), dạng Unicode của nhãn và corpus (NFC/NFD), ký tự ngoài `vi_dict.txt`, phân bố độ dài nhãn, nhãn trùng, dấu hiệu dòng liền kề cùng trang | T-01 | `work/audit/audit.md` + bàn giao |
| **T-03** | coder | Script chia dữ liệu theo §3 → `splits/*.txt`; in số lượng + kiểm tra không giao nhau | T-02 | `splits/`, `src/data/split.py` |
| **T-04** | tester | Thư viện chỉ số `src/eval/metrics.py` (CER/WER/exact theo §3, NFC) + `tests/test_metrics.py` (vd. `abc`/`abd` → CER 1/3; rỗng; NFC vs NFD cho cùng kết quả) | T-01 | pytest xanh |
| **T-05** | tester | Harness `benchmark/run.py --model <tên> --split val\|test [--limit N]`: nạp `src.ocr.<tên>.Model`, đo thời gian, ghi `results/<run-id>/` theo §3; test bằng mô hình giả trả nhãn đúng (CER phải = 0) | T-03, T-04 | harness + `tests/test_harness.py` |
| **T-06** | coder | Adapter **PaddleOCR gốc** (`src/ocr/paddleocr_orig.py`), venv `envs/paddle/`, chế độ chỉ nhận dạng, mô hình tiếng Việt/Latin. **Xác minh "PaddleOCRv6" có tồn tại không**: nếu không, dùng phiên bản mới nhất có mô hình nhận dạng tiếng Việt và ghi rõ trong bàn giao (leader sẽ báo người dùng). Smoke test 20 ảnh | T-01 | adapter + bàn giao có phiên bản chính xác |
| **T-07** | coder | Adapter **VietOCR** (`src/ocr/vietocr.py`), venv `envs/vietocr/`, cấu hình tiền huấn luyện `vgg_transformer`. Smoke test 20 ảnh | T-01 | adapter + bàn giao |
| **T-08** | tester | Chạy PaddleOCR gốc và VietOCR trên **val** rồi **test** (toàn bộ), qua harness. Tuân thủ khóa GPU | T-05, T-06, T-07 | 4 thư mục `results/` + bảng tóm tắt trong bàn giao |
| **T-09** | coder | Bộ sửa lỗi **luật + tần suất** (`src/correct/rules.py`): từ vựng và tần suất từ `vi_syllables.txt`; bigram từ `vi_corpus.txt` (dựng một lần, lưu `work/`); với âm tiết sai/nghi sai sinh ứng viên theo biến thể dấu thanh/dấu mũ rồi chọn theo tần suất + ngữ cảnh. Giữ nguyên dấu câu, chữ số, hoa/thường. **Chỉ dùng corpus, không đọc test** | T-01 | `rules.py` + bàn giao mô tả thuật toán |
| **T-10** | coder | Chỉnh tham số bộ sửa lỗi **chỉ trên dự đoán val** của OCR tốt nhất ở T-08 (tốt nhất = CER val thấp nhất); báo CER val trước/sau | T-08, T-09 | cấu hình chốt + bàn giao |
| **T-11** | tester | Kiểm thử bộ sửa lỗi: `tests/test_correct.py` (rỗng, dấu câu, idempotent, NFC, không làm hỏng văn bản đã đúng — kiểm trên nhãn val: `correct(nhãn)` phải gần như không đổi); đo CER val trước/sau và chỉ ra 30 ví dụ sửa sai | T-08, T-09 | tests xanh + báo cáo |
| **T-12** | coder | `src/pipeline.py` + CLI `python -m src.pipeline <ảnh dòng>` → OCR tốt nhất → `correct` → in văn bản; dùng cấu hình chốt ở T-10 | T-08, T-10 | CLI chạy được |
| **T-13** | tester | **Bảng MVP trên test**: `results/MVP_TABLE.md` (PaddleOCR gốc, VietOCR, OCR tốt nhất + luật); kiểm tra rò rỉ (test ∩ train = ∅, đúng hash split); tái chạy ngẫu nhiên 50 mẫu mỗi dòng và đối chiếu `predictions.csv` | T-11, T-12 | bảng + biên bản kiểm tra |
| **T-14** | coder | README: lệnh dựng môi trường và tái lập từng dòng bảng MVP (dùng đúng lệnh tester đã chạy ở T-13) | T-13 | `README.md` |

```mermaid
flowchart TD
    T01[T-01 Khung · coder] --> T02[T-02 Audit dữ liệu · coder]
    T02 --> T03[T-03 Chia split · coder]
    T01 --> T04[T-04 Metrics · tester]
    T03 --> T05[T-05 Harness · tester]
    T04 --> T05
    T01 --> T06[T-06 Adapter PaddleOCR · coder]
    T01 --> T07[T-07 Adapter VietOCR · coder]
    T05 --> T08[T-08 Chạy val+test · tester]
    T06 --> T08
    T07 --> T08
    T01 --> T09[T-09 Sửa lỗi luật · coder]
    T08 --> T10[T-10 Chỉnh luật trên val · coder]
    T09 --> T10
    T08 --> T11[T-11 Test sửa lỗi · tester]
    T09 --> T11
    T08 --> T12[T-12 Pipeline · coder]
    T10 --> T12
    T11 --> T13[T-13 Bảng MVP · tester]
    T12 --> T13
    T13 --> T14[T-14 README · coder]
    T14 --> G{{Gate MVP · leader}}

    classDef c fill:#d5f5e3,stroke:#1e8449
    classDef t fill:#fdebd0,stroke:#b9770e
    class T01,T02,T03,T06,T07,T09,T10,T12,T14 c
    class T04,T05,T08,T11,T13 t
```
*Xanh: coder · Cam: tester.* Song song ngay từ đầu: coder (T-01→T-02→T-03; T-06, T-07, T-09) và tester (T-04 rồi chờ T-03 cho T-05).

## 6. Chưa chốt (leader đang theo dõi, **không** việc của coder/tester)

1. **Ảnh trang vs ảnh dòng:** đề yêu cầu demo chụp một *trang* sách, nhưng dữ liệu chỉ có ảnh *dòng*. Pipeline trang cần bước phát hiện/tách dòng (có thể dùng bộ phát hiện của PaddleOCR) — lên kế hoạch ở Giai đoạn 2.
2. **"PaddleOCRv6"** chưa xác minh có tồn tại (xem T-06).
3. **DeepSeek-OCR** có thể không vừa GPU 6 GB; phương án (lượng tử hóa, chạy CPU/Kaggle, tập con) quyết ở Giai đoạn 2.
4. **Hạn nộp**: chưa biết.

## 7. Nhật ký leader

| Ngày | Sự kiện |
|---|---|
| 2026-12-01 | Đọc `Detai.docx`, chốt phạm vi MVP, tạo PLAN.md và `handoff/` |
