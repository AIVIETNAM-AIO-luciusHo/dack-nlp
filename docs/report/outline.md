# Dàn ý báo cáo 5-6 trang và bảng kết quả trống · Issue #37

Tài liệu này là khung dàn ý cho **[T-24] Báo cáo PDF 5-6 trang (`#61`)** (bị chặn bởi `#37`, `#59` bảng cuối và `#60` phân tích lỗi). Mọi con số đưa vào báo cáo chính thức bắt buộc dẫn nguồn tới thư mục `results/<run>` tương ứng (đủ `meta.json`, `metrics.json`, `predictions.csv`) và được tính sau chuẩn hóa Unicode NFC.

---

## 1. Phân bổ cấu trúc báo cáo (5-6 trang PDF)

### Tiêu đề & Tóm tắt (~0.3 trang)
* **Nội dung chính:** Giới thiệu ngắn gọn bài toán đọc sách tiếng Việt từ ảnh sang văn bản đúng, tóm tắt hai trụ cột thực nghiệm (nhận dạng OCR và hậu xử lý sửa lỗi dấu/chính tả) cùng cấu hình đạt kết quả tốt nhất trên tập test (`n = 3.518`).
* **Số liệu cần có & nguồn:** CER tốt nhất ở bước OCR và CER tốt nhất sau hậu xử lý - lấy từ bảng cuối (`#59`) và `results/<run>/metrics.json` tương ứng.

### Mục 1. Giới thiệu bài toán và mục tiêu (~0.5 trang)
* **Nội dung chính:** Trình bày thách thức của sách tiếng Việt cổ/cận đại (hệ thống dấu thanh và dấu mũ/râu dày đặc, từ cổ, dấu gạch nối, ảnh scan nhiễu), mục tiêu so sánh 6 cấu hình chuẩn trong đề bài và yêu cầu demo thực tế chụp một trang sách (10 phút).
* **Số liệu cần có & nguồn:** Cơ cấu điểm (Đọc ảnh 35%, Sửa lỗi 35%, Báo cáo + Demo 30%) và ràng buộc phần cứng dùng chung 1 GPU RTX 3050 6 GB - lấy từ `Detai.docx`, `docs/WORKFLOW.md` và `specs/001-mvp-ocr-correction/spec.md`.

### Mục 2. Dữ liệu và cách chia tập (~0.7 trang)
* **Nội dung chính:** Mô tả bộ dữ liệu 70.355 ảnh dòng chữ (`labels.txt`) kèm tài nguyên ngôn ngữ (`vi_dict.txt`, `vi_corpus.txt`, `vi_syllables.txt`). Trình bày quy trình chia `train / val / test = 90 / 5 / 5` (`seed = 42`), gom nhãn trùng về cùng một tập, cố định hash split, chuẩn hóa Unicode NFC và kết quả kiểm tra chống rò rỉ dữ liệu.
* **Số liệu cần có & nguồn:**
  * Tổng số mẫu (70.355), kích thước tập `test` và `val` (`n = 3.518`), tỷ lệ `90/5/5` (`seed = 42`) - từ `splits/*.txt`, `src/data/split.py`, `specs/001-mvp-ocr-correction/spec.md`.
  * Kiểm tra rò rỉ (ĐẠT): `test ∩ train = 0` (cả đường dẫn ảnh lẫn nhãn nguyên văn), `test ∩ val = 0`, `sha256(splits/test.txt) = 5fb895bf799f2998…`, và `rules.build` đã loại 2.357 dòng trùng nhãn `val/test` khỏi `vi_corpus.txt` - từ `results/MVP_TABLE.md` và `meta.json` các run test.

### Mục 3. Phương pháp thực hiện (~1.5 trang)
* **Nội dung chính:** Mô tả ngắn gọn từng cấu hình trong bảng kết quả, cách tổ chức hợp đồng `Model.predict` / `correct()`, kèm sơ đồ pipeline tổng thể (`ảnh trang → tách dòng → OCR → sửa lỗi → văn bản`) cho phần demo.
  * **3.1. Nhóm mô hình OCR:**
    * *PaddleOCR gốc (`PP-OCRv6 medium`):* Chạy chế độ chỉ nhận dạng làm baseline (`src/ocr/paddleocr_orig.py`).
    * *PaddleOCR fine-tune:* Chuyển đổi `train` sang định dạng nhận dạng của PaddleOCR và huấn luyện tinh chỉnh với batch nhỏ phù hợp GPU 6 GB (`#47`, `#49`).
    * *VietOCR (`vgg_transformer`) gốc và fine-tune:* Đánh giá mô hình tiền huấn luyện (`src/ocr/vietocr.py`) và bản tinh chỉnh trên tập train của lớp (`src/ocr/vietocr_ft.py`, `src/ocr/vietocr_train.py`, `#49`).
    * *DeepSeek-OCR:* Đánh giá khả thi FP16/8-bit/4-bit trên Kaggle T4 (`docs/research/deepseek-ocr.md`) và chạy đầy đủ `val/test` (`#54`). *(Ghi chú: lớp cho phép linh hoạt thay đổi mô hình so sánh nếu vướng giới hạn phần cứng/tương thích).*
  * **3.2. Nhóm hậu xử lý sửa lỗi:**
    * *OCR tốt nhất + sửa bằng luật:* Bộ sửa dấu dựa trên luật + tần suất xây từ `vi_syllables.txt` và `vi_corpus.txt` (không đọc `test`), đảm bảo giữ dấu câu, chữ số, hoa/thường và tính idempotent (`src/correct/rules.py`). Bản MVP chốt tham số trên `val`: `{'min_count': 2, 'lam': 1.5, 'margin': 14.0}` (`results/MVP_TABLE.md`); bản cập nhật cho OCR tốt nhất mới nằm ở `#50`.
    * *OCR tốt nhất + sửa bằng LLM DeepSeek:* Khảo sát chạy cục bộ (Ollama, HuggingFace 1.5B/7B) so với DeepSeek API (`docs/research/llm-correction.md`, `#36`), thiết kế prompt chỉ trả văn bản và bộ lọc chống bịa từ (Spec 004).
  * **3.3. Thiết lập đánh giá & đảm bảo tái lập:** Định nghĩa CER (corpus), WER và Exact Match trên NFC (`src/eval/metrics.py`); tiêu chí tái lập (sai lệch GPU không quá ±0,1 điểm phần trăm CER) và quy trình tái chạy kiểm chứng ngẫu nhiên 50 mẫu (`benchmark/recheck.py`, `seed = 13`) đối chiếu `predictions.csv` (`SC-01…SC-03` trong `spec.md`, `results/MVP_TABLE.md`).
* **Số liệu cần có & nguồn:** Phiên bản trọng số, siêu tham số train/suy luận, tham số `correct()`, VRAM đỉnh và kết quả recheck 50 mẫu - lấy từ `src/ocr/vietocr_cfg/*.yml`, `results/MVP_TABLE.md`, `docs/research/deepseek-ocr.md`, `docs/research/llm-correction.md` (`#36`) và `results/<run>/meta.json`.

### Mục 4. Kết quả thực nghiệm (~1.0 trang)
* **Nội dung chính:** Trình bày bảng kết quả chính thức trên tập `test` (`n = 3.518`) cho đủ 6 dòng đề bài (kèm dòng mở rộng `VietOCR fine-tune`), phân tích mức cải thiện khi fine-tune so với OCR gốc, tác động của sửa lỗi bằng luật vs LLM và sự đánh đổi giữa CER, tốc độ và VRAM.
* **Số liệu cần có & nguồn:** Toàn bộ cột CER, WER, Exact Match và kết quả recheck 50 mẫu - lấy từ `results/MVP_TABLE.md`, bảng cuối (`#59`), `#49`, `#54` và từng thư mục `results/<run>/metrics.json`.

### Mục 5. Phân tích lỗi (~0.8 trang)
* **Nội dung chính:** Phân tích định lượng và định tính các nhóm lỗi của OCR tốt nhất, lý giải vì sao bộ sửa dấu bằng luật mang lại cải thiện nhỏ (trên MVP, `VietOCR` có 2.085/3.518 dòng sai trên `val`, gồm 207 dòng chỉ sai hoa/thường; chỉ 1.262/5.472 lỗi ký tự = 23,1% là thuần dấu và 931/5.472 = 17,0% là thuần dấu thanh, nên trần cải thiện của sửa dấu thuần túy thấp). Minh họa 5-8 ví dụ đối chiếu trước/sau khi sửa bằng luật và LLM (gồm cả ca sửa đúng và ca sửa sai/bịa từ).
* **Số liệu cần có & nguồn:** Phân tích lỗi MVP từ `results/MVP_TABLE.md`; phân tích lỗi đầy đủ cho OCR tốt nhất mới và LLM từ Issue `#60` và `results/<run>/predictions.csv`.

### Mục 6. Hạn chế và hướng phát triển (~0.5 trang)
* **Nội dung chính:** Nêu rõ các giới hạn thực tế: (1) nút thắt VRAM 6 GB (`DeepSeek-OCR` FP16 đạt đỉnh ~6,6 GiB; `DeepSeek-R1-Distill-Qwen-7B` 4-bit giữ chỗ ~6,88 GiB, vượt RTX 3050 `6.144 MiB`); (2) năng lực tiếng Việt hạn chế và lỗi bịa từ/sinh `<think>` dài của LLM cục bộ cỡ nhỏ; (3) khoảng trống từ ảnh *dòng* sang ảnh *trang* sách khi demo (`#34`, Spec 005/006); (4) từ cổ, tên riêng và dấu gạch nối ngoài từ điển chuẩn.
* **Số liệu cần có & nguồn:** `docs/research/deepseek-ocr.md` (`results/deepseek-ocr-val20-fp16-20261208-181031-098089`), `docs/research/llm-correction.md` (`#36`), Issue `#34` và kết quả thử nghiệm ~20 ảnh trang tự chụp (Spec 005).

### Mục 7. Kết luận & Tái lập (~0.4-0.5 trang)
* **Nội dung chính:** Chốt hệ thống tối ưu (OCR tốt nhất + hậu xử lý tốt nhất) cho bài toán đọc sách tiếng Việt, tóm tắt lệnh tái lập từ `README.md` (`python -m src.pipeline`, `benchmark/run.py`, `benchmark/recheck.py`) và tài liệu tham khảo chính.
* **Số liệu cần có & nguồn:** Kết luận chốt từ `#59` và hướng dẫn tái lập từ `README.md` (`#15`).

---

## 2. Bảng kết quả trống (6 dòng chính thức trên tập `test`, `n = 3.518`)

> **Quy ước điền bảng:** Các ô đã có kết quả chính thức từ MVP (`results/MVP_TABLE.md`) và cập nhật ngày 11/12 của Lực trong `#37` được ghi chú kèm `*(MVP)*` để làm mốc đối chiếu; toàn bộ các ô `TBD` sẽ được đổ đồng bộ khi đóng `#49`, `#50`, `#54` và `#59`. Mọi số liệu đều dẫn nguồn tới `results/<run>`.

| # | Mô hình / Cấu hình | Giai đoạn | CER | WER | Khớp tuyệt đối (Exact) | Nguồn (`results/<run>` / Issue) |
|---:|---|---|---:|---:|---:|---|
| 1 | PaddleOCRv6 gốc (`PP-OCRv6 medium`) | MVP | `0.1345` *(MVP)* | `0.5335` *(MVP)* | `0.0338` *(MVP)* | `results/paddleocr_orig-test-20261206-215646` · `results/MVP_TABLE.md` |
| 2 | PaddleOCRv6 fine-tune | Giai đoạn 2 | TBD | TBD | TBD | Issue `#47`, `#49` → `results/<paddleocr_ft-test-*>` |
| 3 | VietOCR (`vgg_transformer`) | MVP | `0.0376` *(MVP)* | `0.1247` *(MVP)* | `0.3877` *(MVP)* | `results/vietocr-test-20261207-221055` · `results/MVP_TABLE.md` |
| 4 | DeepSeek-OCR | Giai đoạn 2 | TBD | TBD | TBD | Issue `#54` → `results/<deepseek-ocr-test-*>` *(thử val20: `results/deepseek-ocr-val20-fp16-20261208-181031-098089`)* |
| 5 | OCR tốt nhất + sửa bằng luật | MVP / GĐ 2 | TBD *(MVP trên VietOCR gốc: `0.0376`)* | TBD *(MVP: `0.1234`)* | TBD *(MVP: `0.3943`)* | `results/MVP_TABLE.md` (MVP) · Issue `#50`, `#59` → `results/<best_ocr_rules-test-*>` |
| 6 | OCR tốt nhất + sửa bằng LLM DeepSeek | Giai đoạn 2 | TBD | TBD | TBD | Issue `#36` (`docs/research/llm-correction.md`), Spec 004, `#59` → `results/<best_ocr_llm-test-*>` |

### Dòng thực nghiệm bổ sung (mở rộng của nhóm)

| # | Mô hình / Cấu hình | Tập | CER | WER | Khớp tuyệt đối (Exact) | Nguồn (`results/<run>` / Issue) |
|---:|---|---|---:|---:|---:|---|
| 3b | VietOCR fine-tune (`vgg_transformer`) | `val` | `0.0030` *(đã có)* | TBD | TBD | `results/vietocr_ft-val-20261209-222750` |
| 3b | VietOCR fine-tune (`vgg_transformer`) | `test` | TBD *(tester chạy ở `#49`)* | TBD | TBD | `results/vietocr_ft-test-20261209-225913` · Issue `#49` |

*(Ghi chú: Nếu `VietOCR fine-tune` được chốt làm "OCR tốt nhất mới" ở bảng `TABLE_V2` tại `#49`, báo cáo sẽ ghi rõ tên mô hình gốc dùng cho dòng 5 và dòng 6.)*

---

## 3. Danh sách số liệu cần thu thập và nguồn truy vết

| Nhóm số liệu | Chỉ số / thông tin cần thu thập | Nguồn trong repo / GitHub Issue | Trạng thái |
|---|---|---|---|
| **Dữ liệu, Split & Rò rỉ** | 70.355 ảnh, tỷ lệ `90/5/5` (`seed=42`), `n=3.518` (`val`/`test`), `sha256 splits/test.txt`, 0 rò rỉ, loại 2.357 dòng khỏi corpus | `specs/001-mvp-ocr-correction/spec.md`, `results/MVP_TABLE.md`, `splits/*.txt`, `results/<run>/meta.json` | Đã có |
| **MVP - PaddleOCR gốc** | CER `0.1345`, WER `0.5335`, Exact `0.0338`; recheck 50 mẫu (`42/50` khớp, 8 mẫu lệch 1 ký tự dấu do padding GPU) | `results/MVP_TABLE.md`, `results/paddleocr_orig-test-20261206-215646` | Đã có |
| **MVP - VietOCR gốc** | CER `0.0376`, WER `0.1247`, Exact `0.3877`; recheck 50 mẫu (`50/50` khớp) | `results/MVP_TABLE.md`, `results/vietocr-test-20261207-221055` | Đã có |
| **MVP - VietOCR + luật** | Tham số `{'min_count': 2, 'lam': 1.5, 'margin': 14.0}`; CER `0.0376`, WER `0.1234`, Exact `0.3943`; recheck `50/50`; tỉ lệ thay đổi trên nhãn đúng (`US2`) | `results/MVP_TABLE.md`, `benchmark/correct_report.py`, `src/correct/rules.py` | Đã có (bản MVP) |
| **Phân tích lỗi MVP (val)** | 2.085/3.518 dòng sai (207 sai hoa/thường); 1.262/5.472 lỗi ký tự (23,1%) thuần dấu; 931/5.472 (17,0%) thuần dấu thanh | `results/MVP_TABLE.md` | Đã có |
| **GĐ2 - VietOCR fine-tune** | CER `val` `0.0030`; CER/WER/Exact `test`, recheck 50 mẫu, cấu hình huấn luyện | `results/vietocr_ft-val-20261209-222750`, `results/vietocr_ft-test-20261209-225913`, Issue `#49` | Chờ xác nhận `#49` |
| **GĐ2 - PaddleOCR fine-tune** | CER, WER, Exact, cấu hình batch 6 GB, recheck 50 mẫu trên `test` | Issue `#47`, `#49` (`TABLE_V2`) → `results/<run>` | Chưa xong |
| **GĐ2 - DeepSeek-OCR** | Khả thi val20 FP16 (`CER 44.60%`, `WER 87.57%`, `0.874 s/ảnh`, VRAM đỉnh `6594.8 MiB`); số liệu toàn tập `val/test` | `docs/research/deepseek-ocr.md`, `results/deepseek-ocr-val20-fp16-20261208-181031-098089`, Issue `#54` | Chờ `#54` |
| **GĐ2 - Sửa bằng luật (mới)** | CER, WER, Exact sau khi chỉnh `correct()` cho OCR tốt nhất mới | Issue `#50`, `#59` → `results/<run>` | Chưa xong |
| **GĐ2 - LLM DeepSeek sửa lỗi** | Khảo sát cục bộ vs API (`#36`), CER/WER/Exact trên `test`, tốc độ, chi phí, tỉ lệ bịa từ | `docs/research/llm-correction.md` (`#36`), Spec 004, Issue `#59` → `results/<run>` | Chờ Spec 004 |
| **Bảng cuối & Phân tích lỗi** | Bảng tổng hợp 6 dòng cuối, phân loại lỗi & ví dụ trước/sau cho báo cáo | Issue `#59`, Issue `#60`, `results/<run>/predictions.csv` | Chưa xong |
| **Demo trang → văn bản** | Quy trình tách dòng + giao diện, kết quả thử ~20 ảnh trang tự chụp | Issue `#34`, Spec 005/006 | Chưa xong |

---

## 4. Đề xuất mẫu trình bày báo cáo

| Tiêu chí | LaTeX (Đề xuất) | Microsoft Word / Google Docs |
|---|---|---|
| **Kiểm soát giới hạn 5-6 trang** | Rất chặt chẽ; bảng, hình, chú thích và tham chiếu chéo (`\ref`) căn đều tự động, không vỡ trang khi xuất PDF. | Dễ nhảy trang hoặc lệch khung bảng khi bổ sung số liệu hoặc mở trên máy khác nhau. |
| **Quản lý phiên bản trên Git** | Mã nguồn `.tex` là văn bản thuần, dễ review diff theo từng PR/issue, đồng bộ với quy trình QA của repo. | File `.docx` là nhị phân, khó review diff trên GitHub. |
| **Phối hợp biên soạn** | Dễ soạn bằng TeX Live/Overleaf (hoặc nền tảng LaTeX trực tuyến) rồi đồng bộ `.tex` vào repo; chỉ xuất PDF khi nộp. | Tiện bình luận trực tiếp nếu cả nhóm cùng góp ý văn phong. |

* **Đề xuất chốt với Lực:** Dùng **LaTeX 1 cột** (khổ A4, cỡ chữ 10.5-11pt, hỗ trợ UTF-8 tiếng Việt, tránh 2 cột để bảng 6 dòng đủ rộng và rõ ràng), nhắm gọn trong đúng **5-6 trang**. Nếu Lực cần duyệt nội dung chữ nhanh trước khi dàn trang thì có thể nháp văn bản trên Markdown/Docs theo dàn ý này rồi đổ vào mẫu LaTeX ngay khi `#59` và `#60` khóa số.