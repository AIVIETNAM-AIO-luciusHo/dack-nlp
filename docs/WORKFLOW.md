# Quy trình làm việc — dack-nlp

Đề: **"Đọc sách tiếng Việt: từ ảnh ra văn bản đúng"** (`my-docs/Detai.docx`). Ảnh trang sách → OCR → sửa lỗi dấu → văn bản đúng. Đo CER trên tập test tự chia, điền bảng 6 dòng, nộp code + README + báo cáo PDF 5–6 trang, demo 10 phút (chụp một trang sách, chạy ra văn bản).

> File này là **thiết kế quy trình** (ai làm gì, task chặn nhau thế nào, QA ra sao). Kế hoạch đang chạy nằm ở `PLAN.md` và `specs/`. Cập nhật: 2026-12-01.

**Mục lục:** 1 Bản đồ đề bài · 2 Con người và phiên Claude · 3 Issue có block · 4 Ba giai đoạn · 5 QA (CODEOWNERS, Ruleset, CI, Dependabot) · 6 Spec Kit · 7 Rủi ro

## 1. Bản đồ đề bài

| Dòng bảng kết quả (CER trên test) | Điểm | Giai đoạn |
|---|---|---|
| PaddleOCRv6 gốc | Đọc ảnh 35% | **MVP** |
| VietOCR | Đọc ảnh 35% | **MVP** |
| OCR tốt nhất + sửa bằng luật | Sửa lỗi 35% | **MVP** |
| PaddleOCRv6 fine-tune | Đọc ảnh 35% | Giai đoạn 2 |
| DeepSeek-OCR | Đọc ảnh 35% | Giai đoạn 2 |
| OCR tốt nhất + sửa bằng LLM DeepSeek | Sửa lỗi 35% | Giai đoạn 2 |
| README tái lập, báo cáo 5–6 trang, demo 10 phút | Báo cáo + demo 30% | Giai đoạn 3 |

Dữ liệu: 70.355 ảnh **dòng chữ**, tất cả đều có nhãn (`labels.txt`), kèm `vi_dict.txt`, `vi_corpus.txt`, `vi_syllables.txt`. Nhóm tự chia train/test. Phần cứng: một GPU RTX 3050 6 GB dùng chung.

**Khoảng trống của đề:** demo chụp một *trang* sách nhưng dữ liệu chỉ có ảnh *dòng*. Cần thêm bước tách dòng từ ảnh trang (giai đoạn 3) — đây không phải một dòng trong bảng nhưng ảnh hưởng 30% điểm demo.

## 2. Con người và phiên Claude

Có **hai loại người làm**: người thật trên GitHub và **ba phiên Claude độc lập** (không phải subagent) cùng chạy trên thư mục này, chỉ trao đổi qua file.

| Ai | Vai trò | Phụ trách | Quyền duyệt |
|---|---|---|---|
| **Lực** (`AIVIETNAM-AIO-luciusHo`) | Leader, AI engineer, QA | Quyết định mô hình/số liệu, duyệt gate, vận hành QA; làm việc với phiên `nlp-leader` | Mọi PR |
| **phiên `nlp-leader`** | Lập kế hoạch cùng Lực | Viết `PLAN.md`, `specs/`, `.github/`; đọc `handoff/` và tổng kết; **không viết code sản phẩm** | — |
| **phiên `nlp-coder`** | Thực thi | Dữ liệu, adapter OCR, sửa lỗi, pipeline, fine-tune | — |
| **phiên `nlp-tester`** | Kiểm tra + chạy | Chỉ số, harness, test, chạy benchmark, kiểm tra rò rỉ, tái chạy mẫu | — |
| **Kiên** (`TrongKiennn`, fullstack) | Người thật, giai đoạn 3 | Giao diện demo, đóng gói; đồng owner để duyệt chéo với Lực | PR phần web/API và PR của Lực |
| **Toàn** (`ahihitoanne`) | Người thật, hỗ trợ | Chạy theo lệnh có sẵn các việc nặng GPU không vừa máy chung (vd. DeepSeek-OCR trên Kaggle/Colab) và ghi Result card | — |
| **Quang** (`vmq-16`, *chưa xác nhận đúng người*) | Người thật, hỗ trợ | Chạy đánh giá sửa lỗi bằng LLM, gom số liệu, soạn báo cáo | — |

Toàn và Quang **không finetune hay thiết kế**: chỉ nhận issue có sẵn lệnh chạy chính xác và nơi lưu kết quả. Phân công người thật từ giai đoạn 2 là **đề xuất**, Lực chốt khi mở giai đoạn đó.

Giao thức phiên Claude (đã ghi ở `CLAUDE.md`): nhận vai theo tên phiên; coder/tester đọc `PLAN.md` và làm task sẵn sàng **không chờ người dùng**; ghi kết quả vào `handoff/<role>/<ID>.md`; mỗi phiên chỉ sửa đường dẫn của mình; không `git commit/push`. Leader tổng kết `handoff/` cho Lực.

```mermaid
flowchart LR
    U([Lực]) <--> L[nlp-leader<br/>kế hoạch + tổng kết]
    L -- viết --> P[(PLAN.md + specs/)]
    P -- đọc --> C[nlp-coder]
    P -- đọc --> T[nlp-tester]
    C -- ghi --> H[(handoff/coder)]
    T -- ghi --> H2[(handoff/tester)]
    H --> L
    H2 --> L
    L -- tạo/đóng issue, PR --> GH[(GitHub: Issues, CI, Ruleset)]
    GH --> K[Kiên · Toàn · Quang]
```

## 3. Issue có block

Mỗi task `T-xx` trong `PLAN.md` ↔ `specs/*/tasks.md` ↔ một GitHub issue **cùng ID**. Quy tắc:

1. **Blocked by**: chỉ nhận khi mọi issue phụ thuộc đã đóng. Đặt cả quan hệ gốc của GitHub (Relationships → Blocked by) lẫn danh sách trong thân issue.
2. Còn phụ thuộc mở → nhãn `status:blocked`; hết → `status:ready`.
3. Người đóng task **comment "Unblocks #…"** và đổi nhãn issue kế tiếp.
4. Phiên Claude không dùng GitHub để biết việc: họ đọc `PLAN.md` và coi task sẵn sàng khi file `handoff/<role>/<ID>.md` của các phụ thuộc có `status: done`. Leader giữ GitHub và `PLAN.md` đồng bộ.

Mẫu issue: `.github/ISSUE_TEMPLATE/task.md`. Vòng đời: `blocked → ready → doing → review → done`.

## 4. Ba giai đoạn

```mermaid
flowchart LR
    A[Khởi tạo<br/>khung QA + Spec Kit] --> B[MVP<br/>spec 001]
    B --> G1{{Gate MVP}}
    G1 --> C[Giai đoạn 2<br/>fine-tune · DeepSeek-OCR · LLM]
    C --> G2{{Gate 2}}
    G2 --> D[Giai đoạn 3<br/>trang→dòng · demo · báo cáo]
    D --> G3{{Nộp}}
```

### 4.1 MVP — `specs/001-mvp-ocr-correction/` (đã lập kế hoạch)

3 dòng bảng đầu, không finetune. Task `T-01…T-14`, hai phiên Claude chạy song song; xem `PLAN.md` §5 (nghiệm thu chi tiết) và sơ đồ phụ thuộc trong đó. **Gate MVP**: `results/MVP_TABLE.md` có 3 dòng trên test, `python -m src.pipeline <ảnh dòng>` chạy được, README có lệnh tái lập.

### 4.2 Giai đoạn 2 — dự kiến (Lực chốt chi tiết sau Gate MVP, mỗi nhóm là một spec Spec Kit)

| Spec | Việc | Ai | Chặn bởi |
|---|---|---|---|
| `002-finetune-paddleocr` | Chuyển train split sang định dạng huấn luyện nhận dạng của PaddleOCR; fine-tune (batch nhỏ cho 6 GB, lưu checkpoint theo val); đánh giá val/test | coder → tester | Gate MVP |
| `003-deepseek-ocr` | Xác minh chạy được (lượng tử hóa / máy khác); adapter theo hợp đồng `Model.predict`; chạy val/test, có thể trên tập con nếu quá chậm và **ghi rõ** | coder → Toàn (chạy) | Gate MVP |
| `004-llm-correction` | `correct()` dùng LLM DeepSeek (cách chạy cục bộ hay API do Lực chốt), prompt ép trả về **chỉ văn bản**, kiểm tra không "bịa" thêm/bớt; đo CER | coder → Quang (chạy) | Gate MVP |

Ba spec độc lập nhau nên chạy song song; riêng GPU phải xếp hàng bằng khóa `handoff/GPU.lock`. **Gate 2**: đủ 6 dòng bảng trên test.

### 4.3 Giai đoạn 3 — dự kiến

| Spec | Việc | Ai | Chặn bởi |
|---|---|---|---|
| `005-page-pipeline` | Ảnh trang → tách dòng (bộ phát hiện của PaddleOCR) → OCR tốt nhất → sửa lỗi → ghép văn bản trang; kiểm tra trên ~20 ảnh trang tự chụp | coder + tester | Gate 2 |
| `006-demo-ui` | Giao diện tải/chụp ảnh trang → hiện văn bản (Streamlit hoặc web) | Kiên | `005` |
| `007-report-demo` | Bảng cuối + phân tích lỗi + báo cáo 5–6 trang; kịch bản demo 10 phút, chạy thử | Quang soạn, Lực duyệt, Toàn dựng demo thử | `005`, `006` |

## 5. QA của Lực

Mục tiêu: không có thay đổi nào vào `main` mà chưa qua máy kiểm và chưa có người đúng chuyên môn duyệt; mọi con số tái lập được. Cấu hình thực tế đã nằm trong `.github/`.

| Lớp | Công cụ (file) | Bắt lỗi gì |
|---|---|---|
| L0 | `.pre-commit-config.yaml` | Lỗi `ruff`, lỡ commit dữ liệu/trọng số |
| L1 | `.github/workflows/ci.yml` — job `lint`, `test`, `repo-guard`, `pr-hygiene` | Lỗi mã, test hỏng, file cấm, PR không gắn issue |
| L2 | `.github/CODEOWNERS` | Sai người duyệt |
| L3 | `.github/rulesets/main-protection.json` | Đẩy thẳng `main`, bỏ qua review/CI, force-push |
| L4 | `.github/dependabot.yml` | Thư viện lỗi thời/lỗ hổng; nâng phiên bản làm lệch CER |
| L5 | Result card + tái chạy mẫu | Số liệu không tái lập, rò rỉ test |
| L6 | Gate (Gate MVP, Gate 2, Nộp) | Chuyển giai đoạn khi chưa đạt |

```mermaid
flowchart LR
    DEV[Commit trên nhánh] --> PC[L0 pre-commit] --> PR[Mở PR · Closes #]
    PR --> CI{L1 CI}
    CI -- đỏ --> DEV
    CI -- xanh --> CO{L2 code owner duyệt}
    CO -- sửa --> DEV
    CO -- duyệt --> RS{L3 Ruleset đủ điều kiện?}
    RS -- đủ --> MG[Squash merge vào main] --> UN[Comment 'Unblocks …']
    DB[L4 Dependabot PR hằng tuần] --> CI
    MG -.-> RC[L5 Result card + tái chạy 50 mẫu] -.-> GT{{L6 Gate}}
```

### 5.1 CODEOWNERS
Dòng khớp cuối cùng thắng. Mọi đường dẫn có **hai owner** (Lực + Kiên) vì tác giả PR không tự duyệt được PR của mình. Riêng `/.github/ /.specify/ /scripts/ PLAN.md CLAUDE.md /results/` chỉ Lực (luật chơi và số liệu). Owner phải có quyền write: lời mời Kiên và Quang đang chờ chấp nhận, trong lúc đó GitHub bỏ qua owner đó.

### 5.2 Ruleset `main-protection`
Một approval; bắt buộc code owner duyệt; duyệt lại khi có commit mới; người push cuối không tự duyệt; giải quyết hết bình luận; chỉ squash; lịch sử tuyến tính; cấm xóa và force-push; bắt buộc 4 check `lint`, `test`, `repo-guard`, `pr-hygiene` và nhánh phải mới nhất. Bypass chỉ vai trò Repository admin, chế độ "pull request only".

**Hệ quả cần biết:** ba phiên Claude đẩy code bằng tài khoản của Lực, nên Lực không tự duyệt được các PR đó. Kiên (hoặc admin bypass có ghi lý do vào PR) phải duyệt. Đổi tên job trong `ci.yml` là phá ruleset — phải sửa cùng PR.

### 5.3 CI
Chạy CPU, không dữ liệu thật: chỉ kiểm tra tính đúng đắn bằng `tests/fixtures/` nhỏ. Test hợp đồng bắt buộc: chỉ số CER/WER trên ví dụ có đáp án tay, chuẩn hóa NFC, split không giao nhau, `Dataset`/adapter trả đúng kiểu, `correct()` idempotent và giữ dấu câu. Không dùng `paths:` ở cấp workflow (check treo Pending). Hai chỗ nới lỏng tạm thời có chú thích `shortcut:` trong `ci.yml`.

### 5.4 Dependabot
Hằng tuần cho `github-actions` và `pip`. `torch*`, `paddle*` chỉ tự nâng patch; `numpy` không nâng major — thư viện mô hình đổi phiên bản có thể làm lệch CER. Chạm thư viện mô hình chỉ merge khi chạy lại đánh giá nhanh trên tập con val cố định và CER lệch trong ngưỡng Lực đặt. Cảnh báo bảo mật xử lý trong tuần. Khi `envs/<mô-hình>/requirements.txt` xuất hiện (T-06/T-07), thêm `/envs/*` vào `directories`.

### 5.5 Result card
Mọi số liệu nằm ở `results/<run-id>/`: `meta.json` (mô hình, phiên bản/hash trọng số, lệnh, commit, seed, hash split, phần cứng), `metrics.json`, `predictions.csv`. Lực/tester tái chạy ngẫu nhiên 50 mẫu mỗi dòng bảng và đối chiếu. Thiếu `meta.json` = không tính. Test chỉ dùng điền bảng, không chỉnh gì dựa trên test.

### 5.6 PR bị chặn — tra nhanh
| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| Check "Expected — waiting" mãi | Đổi tên job, hoặc path filter | Đặt tên khớp ruleset |
| Cần code owner dù đã có approve | Approve không phải owner của đường dẫn đó | Xem dòng CODEOWNERS khớp cuối |
| Không ai duyệt được PR của Lực | Tác giả = tài khoản Lực, Kiên chưa nhận lời mời | Kiên nhận lời mời hoặc admin bypass có lý do |
| Approve biến mất | Có commit mới | Duyệt lại |

## 6. Spec Kit

Đã cài (`.specify/`, skill `/speckit-*` trong `.claude/skills/`). Constitution ở `.specify/memory/constitution.md` (≤ 1 trang). Mỗi feature một thư mục `specs/NNN-tên/` có `spec.md`, `plan.md`, `tasks.md`. Luồng: `constitution → specify → clarify → plan → tasks → analyze → checklist → implement`; `checklist` là công cụ QA yêu cầu của Lực, `converge` bổ sung việc còn thiếu.

Tối ưu ngữ cảnh:
- Mỗi phiên chỉ nạp **một** thư mục spec (`SPECIFY_FEATURE=001-mvp-ocr-correction`); không nạp spec khác.
- `spec.md` ghi mục tiêu và tiêu chí chấp nhận, không nhét code; kỹ thuật ở `plan.md`.
- **Không đưa dữ liệu vào ngữ cảnh** (`my-docs/data/**`, `predictions.csv`, trọng số). Agent đọc `metrics.json` và `results/SUMMARY.md` ≤ 1 trang.
- Làm từng task rồi mở phiên mới; trạng thái hiện tại ghi đầu `tasks.md` hoặc `handoff/`.
- `CLAUDE.md` chỉ trỏ tới `PLAN.md`, `specs/`, tài liệu này — không chép lại.

Quan hệ với `PLAN.md`: `tasks.md` giữ cấu trúc phụ thuộc theo định dạng Spec Kit; `PLAN.md` giữ nghiệm thu chi tiết và điều phối hai phiên thực thi. **Cùng ID `T-xx`**; mâu thuẫn thì `PLAN.md` thắng cho đến khi leader đồng bộ.

## 7. Rủi ro

| Rủi ro | Phát hiện ở | Cách xử lý |
|---|---|---|
| "PaddleOCRv6" có thể không tồn tại | T-06 | Dùng phiên bản mới nhất có mô hình nhận dạng tiếng Việt, ghi rõ; Lực báo giảng viên |
| Dòng liền kề cùng trang rơi vào train và test → CER lạc quan | T-02, T-03 | Gom nhãn trùng cùng tập; Lực xem báo cáo T-02 trước khi chốt split |
| DeepSeek-OCR không vừa 6 GB | Spec 003 | Lượng tử hóa, máy khác (Kaggle/Colab) hoặc chạy tập con có ghi chú |
| DeepSeek LLM cần API/ngoài máy trong khi dự án offline-first | Spec 004 | Lực chốt cách chạy (cục bộ hay API) trước khi mở spec |
| Demo trang sách không có bước tách dòng | Spec 005 | Lập kế hoạch sớm ở Gate MVP |
| Unicode NFC/NFD lẫn lộn làm sai CER | T-02, T-04 | Chuẩn hóa NFC; test giữ hợp đồng |
| Tranh GPU giữa các phiên | mọi giai đoạn | Khóa `handoff/GPU.lock`, một job GPU một lúc |
| Hai phiên Claude ghi đè file nhau | mọi giai đoạn | Phân quyền đường dẫn trong `PLAN.md` §3; không `git` trong phiên thực thi |
| Dataset đưa nhầm lên repo public | mọi giai đoạn | `repo-guard`, `pre-commit`, `.gitignore`; kiểm tra giấy phép dataset |
