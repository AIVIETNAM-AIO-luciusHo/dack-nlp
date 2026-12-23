# Đọc sách tiếng Việt: từ ảnh ra văn bản đúng

**Nhóm:** Hồ Văn Lực (24120374), Vũ Minh Quang (24120128), Mạnh Trọng Kiên (22120167), Phạm Đức Toàn (24120467)
**Mã nguồn:** repo `dack-nlp` · **Hạn nộp:** 30/12/2026

> **BẢN NỀN (24/12).** Mọi số lấy từ `results/TABLE_FINAL.md` và `results/<run>/metrics.json`; ô `[CẦN ĐIỀN]` là phần chưa có dữ liệu (chủ yếu demo ảnh thật, #58). Mỗi người sửa phần của mình (xem cuối file); không thay số khi chưa đối chiếu nguồn. Khi chốt, xoá khối này, chuyển sang mẫu nộp (Word/LaTeX) và cắt còn 5–6 trang.

## Tóm tắt
Nhóm xây dựng hệ thống đọc sách tiếng Việt từ ảnh: ảnh dòng chữ → nhận dạng ký tự (OCR) → sửa lỗi dấu và chính tả, rồi đo trên tập test tự chia (3.518 dòng). Kết quả chính: PaddleOCR gốc có CER 13,45% trên test; sau khi fine-tune (PP-OCRv6 small, 12 epoch trên Colab T4) CER còn **0,246%** (91,6% dòng khớp hoàn toàn). Hai cách sửa lỗi theo đề (luật + tần suất, và LLM DeepSeek) giúp được OCR yếu nhưng **không giúp** OCR đã fine-tune: luật giảm CER của PaddleOCR gốc từ 13,45% xuống 12,41% nhưng không có cấu hình nào cải thiện bản fine-tune, còn DeepSeek làm CER tăng từ 0,246% lên 0,298%. Chúng tôi báo cáo các kết quả âm này đúng như đo được.

## 1. Bài toán và mục tiêu
Sách tiếng Việt cận đại có mật độ dấu thanh, dấu mũ/râu cao, chính tả cổ (ví dụ "nghiã", "phiá", "Chuá"), dấu gạch nối và ảnh scan nhiễu. Đề bài yêu cầu so sánh: PaddleOCR (gốc và fine-tune), VietOCR, DeepSeek-OCR; hai cách sửa lỗi (luật + tần suất; LLM DeepSeek); báo cáo CER trên test; và demo chụp một trang sách tại chỗ ra văn bản. Ràng buộc thực tế: một GPU RTX 3050 6 GB dùng chung, nên các tác vụ nặng chạy trên Colab/Kaggle.

## 2. Dữ liệu và đánh giá
**Dữ liệu.** 70.355 ảnh, mỗi ảnh một dòng chữ kèm nhãn (`labels.txt`); kèm `vi_corpus.txt` (~884 nghìn dòng), `vi_syllables.txt` (~8,5 nghìn âm tiết có tần suất) và `vi_dict.txt` (246 ký tự).
**Chia tập.** `train/val/test = 90/5/5`, seed 42, cố định một lần: 63.319 / 3.518 / 3.518 ảnh. Các nhãn trùng nhau được xếp cùng một tập. Chuẩn hoá Unicode NFC.
**Chống rò rỉ.** Đã kiểm: `test ∩ train = 0` và `test ∩ val = 0` (cả đường dẫn lẫn nhãn nguyên văn), sha256 của `splits/test.txt` khớp mọi run test, và 2.357 dòng corpus trùng nhãn val/test được loại khỏi bộ sửa lỗi (`results/TABLE_FINAL.md`).
**Quy tắc.** Tham số, prompt và checkpoint chỉ chọn trên **val**; test chạy **đúng một lần** cho mỗi dòng bảng.
**Chỉ số.** CER mức corpus (tổng khoảng cách chỉnh sửa / tổng ký tự nhãn), WER, và khớp tuyệt đối (exact), đều sau NFC (`src/eval/metrics.py`). Tái lập: chạy lại 50 mẫu ngẫu nhiên (seed 13) và so với `predictions.csv`; PaddleOCR gốc khớp 42/50 (8 mẫu lệch 1 ký tự dấu do GPU/padding), các dòng còn lại đã recheck đều 50/50.

## 3. Phương pháp
### 3.1 Mô hình OCR
- **PaddleOCR gốc** (`PP-OCRv6` medium, chỉ nhận dạng): baseline.
- **PaddleOCR fine-tune** (`PP-OCRv6` small rec). Khởi tạo từ trọng số tiền huấn luyện v6 small, thay đầu CTC theo `vi_dict.txt` (từ điển v6 gốc thiếu nhiều chữ Việt xếp chồng dấu như "ạ", "ậ", "ệ"; hàng của ký tự trùng được chép, ký tự mới khởi tạo ngẫu nhiên). Ảnh 48×1536, batch 16, AMP, lr 2e-4 (warmup 1 epoch, cosine), **12 epoch = 47.484 bước** trên Colab T4; đánh giá mỗi ~1 epoch trên 500 ảnh val (`val500`) để chọn `best_accuracy`. Không dùng test.
- **VietOCR** (`vgg_transformer`): bản gốc, và bản fine-tune với chiều rộng tối đa 1024 (bản gốc cắt ở 512), thêm ký tự `–“”—«»•ç` vào vocab, 32.000 bước, batch 16, AMP (khoảng 2 giờ trên RTX 3050).
- **DeepSeek-OCR**: chạy FP16 trên Kaggle T4, prompt `Free OCR.`, ảnh 1024×1024; các cấu hình 8-bit và 4-bit lỗi, và đỉnh VRAM (6.928 MiB) vượt RTX 3050 6 GB.
### 3.2 Sửa lỗi
- **Luật + tần suất** (`src/correct/rules.py`): với mỗi âm tiết nghi ngờ, thay bằng ứng viên cùng chữ gốc (bỏ dấu) có tần suất cao hơn trong `vi_syllables.txt`/corpus, có ngưỡng `min_count`, trọng số `lam` và biên `margin`; giữ nguyên dấu câu, số, hoa/thường. Tham số mạnh `{min_count 2, lam 1,5, margin 14}` chọn trên val cho OCR yếu.
- **LLM DeepSeek** (`src/correct/llm.py`): API `deepseek-flash`, tắt chế độ suy luận, `temperature 0`. Prompt yêu cầu chỉ sửa lỗi dấu/nhận dạng hiển nhiên, giữ số từ, không giải thích. Chỉ gửi dòng "nghi ngờ" (có âm tiết tần suất < 2) để giảm chi phí; có lớp bảo vệ giữ nguyên đầu vào nếu đầu ra rỗng, nhiều dòng, có giải thích hoặc lệch số từ/độ dài. CER vẫn tính trên đủ 3.518 dòng. Thử mô hình cục bộ (`DeepSeek-R1-Distill` 1,5B/7B) không đạt trên mẫu 10 câu (sinh `<think>` dài, bịa từ), nên chọn API.
### 3.3 Demo
Pipeline: ảnh trang → tách dòng (PaddleOCR TextDetection + chỉnh nghiêng) → OCR → (tuỳ chọn) sửa lỗi → văn bản. Giao diện Streamlit (`web/app.py`) cho tải/chụp ảnh, xem khung từng dòng, thời gian và tải `.txt`. Tách dòng đúng 548/548 dòng trên 40 trang ghép; một ảnh chụp điện thoại nghiêng khoảng 6,5° tách được 10/11 dòng (`docs/research/page-lines.md`).

## 4. Kết quả (test, n = 3.518)
| Hệ thống | CER | WER | Exact | Nguồn |
|---|---|---|---|---|
| PaddleOCR gốc | 0,13454 | 0,5335 | 0,0338 | `paddleocr_orig-test-20261206-215646` |
| PaddleOCR gốc + luật (đối chứng) | 0,12413 | 0,4792 | 0,0441 | cùng run + `correct()` |
| VietOCR gốc | 0,03763 | 0,1247 | 0,3877 | `vietocr-test-20261207-221055` |
| VietOCR fine-tune | 0,00327 | 0,0156 | 0,8971 | `vietocr_ft-test-20261209-225913` |
| DeepSeek-OCR | 0,06775 | 0,1318 | 0,3584 | `deepseek-ocr-test-20261210-233902` |
| **PaddleOCR fine-tune (OCR tốt nhất)** | **0,00246** | **0,0120** | **0,9156** | `paddleocr_ft-test-20261219-234630` |
| PaddleOCR fine-tune + luật | 0,00246 | 0,0120 | 0,9156 | tham số no-op |
| PaddleOCR fine-tune + LLM DeepSeek | 0,00298 | 0,0133 | 0,9042 | `paddleocr_ft+llm-test-20261222-230747` |

*Bảng 1. Đủ 6 dòng đề yêu cầu (PaddleOCR gốc, PaddleOCR fine-tune, VietOCR, DeepSeek-OCR, OCR tốt nhất + luật, OCR tốt nhất + LLM; VietOCR có thêm bản fine-tune) cộng dòng đối chứng "PaddleOCR gốc + luật". Val của OCR tốt nhất: CER 0,00214, WER 0,0103, exact 0,9306.*

**Nhận xét.**
1. **Fine-tune là yếu tố quyết định.** PaddleOCR giảm CER khoảng 55 lần (13,45% → 0,246%), VietOCR 11 lần (3,76% → 0,33%). Với PaddleOCR gốc, phần lớn lỗi là ký tự bị thiếu (9.261 phép) và mũ/râu/đ (4.096); sau fine-tune còn 41 và 45.
2. **PaddleOCR fine-tune nhỉnh hơn VietOCR fine-tune** (0,246% so với 0,327%), và nhanh hơn theo cột s/ảnh của `TABLE_FINAL.md` (≈0,01 so với ≈0,49 giây mỗi dòng; đo trên máy/GPU khác nhau nên chỉ mang tính tham khảo). Chọn "OCR tốt nhất" theo **val** (0,00214 so với 0,0030), không theo test.
3. **DeepSeek-OCR kém** (6,77%): đọc được nhưng tốn VRAM và đôi khi trả về nội dung không liên quan (một ảnh sinh bảng HTML, riêng ảnh đó 4.071 phép chèn).
4. **Sửa bằng luật:** giúp OCR yếu (13,45% → 12,41%; 1.178 dòng tốt lên, 364 xấu đi) nhưng với OCR tốt thì không cấu hình nào giảm CER val 0,00214 (tốt nhất 0,00287), nên bộ sửa chốt là no-op và dòng "+ luật" bằng dòng OCR. Chỉ khoảng 17–23% lỗi của VietOCR gốc là thuần dấu, nên trần cải thiện của luật nhỏ.
5. **Sửa bằng LLM:** CER tăng 0,00246 → 0,00298. Trên 3.518 dòng, LLM sửa đúng 11 dòng vốn sai nhưng **làm sai 51/3.221 dòng vốn đúng** (1,58%); 13 phản hồi bị lớp bảo vệ chặn. Chi phí chỉ khoảng 0,01 USD cho mỗi lần chạy (232 dòng gửi, ≈0,43 giây mỗi dòng gửi).

## 5. Phân tích lỗi
Chi tiết ở `docs/report/error-analysis.md`. Với PaddleOCR fine-tune còn 377 phép sửa trên 153.117 ký tự: thanh 138, mũ/râu/đ 45, hoa/thường 3, thiếu 41, thừa 44, ký hiệu 53, khác 53; lỗi tập trung ở dòng dài (>60 ký tự có 27 lỗi thanh trong 622 dòng). Ví dụ: "dể" thay vì "để" (mũ/râu/đ), "chỉ" → "chi" (thanh), "BINH THƯ" → "BINH-THƯ" (ký hiệu).
**Vì sao LLM sai.** Trong 51 dòng đúng bị sửa sai, 23 dòng LLM "hiện đại hoá" chính tả cổ có trong nhãn (`nghiã` → `nghĩa`, `phiá` → `phía`, `bỡi` → `bởi`), còn lại là sửa tên riêng và từ phiên âm (`MẶU-CÔNG` → `MẬU-CÔNG`, `Tu-đà-huờn` → `Tu-đà-hoàn`, `annam` → `Annam`). Nói cách khác, mục tiêu "đọc đúng bản in" xung đột với tri thức chính tả hiện đại của LLM. LLM có sửa được vài lỗi thật (`trch` → `trích`) nhưng không đủ bù. **Bài học:** hậu xử lý chỉ có ích khi OCR còn yếu; khi OCR đã tốt cần ràng buộc chặt hơn (từ điển chính tả cổ, chỉ sửa khi OCR có độ tin cậy thấp).

## 6. Demo
`[CẦN ĐIỀN — Kiên, #58]`: kết quả chạy `paddleocr_ft` trên ≥5 ảnh chụp sách thật (số dòng tách đúng, số dòng đọc đúng, thời gian trên máy demo), ảnh minh hoạ giao diện, và phương án dự phòng (video, VietOCR fine-tune). Lệnh chạy: `PADDLE_FT_DIR=work/ft/infer streamlit run web/app.py`, chọn "PaddleOCR fine-tune"; để chế độ sửa lỗi ở Mặc định/Tắt vì luật và LLM đều không có lợi với mô hình này (`web/README.md`).

## 7. Hạn chế
- **Chọn checkpoint trên một phần val:** 500 ảnh đầu của val (`val500`) dùng để chọn `best_accuracy` nên CER val hơi lạc quan; trên 3.018 ảnh val còn lại PaddleOCR fine-tune đạt 0,00145, VietOCR fine-tune 0,00213. Số báo cáo cuối là CER test, chạy một lần.
- **Dòng, không phải trang:** test gồm ảnh dòng cắt sẵn; bước tách dòng chỉ được kiểm trên trang ghép và vài ảnh chụp thật, nên chất lượng thực tế trên trang sách còn phụ thuộc tách dòng.
- **Một lần huấn luyện, một seed:** chưa đo độ biến thiên giữa các lần train.
- **Không giải thích được vì sao thất bại cục bộ:** các lần fine-tune Paddle trên RTX 3050 (2 epoch) cho CER val300 0,66–0,78 và các hướng khác dừng ở ≈0,19 (latin v5, cắt đoạn ngắn); bản Colab 12 epoch đạt 0,00214. Giả thuyết (chưa kiểm chứng): khác biệt đến từ số epoch.
- **DeepSeek-OCR** chỉ chạy được trên GPU lớn hơn máy nhóm; LLM tính trên mẫu nghi ngờ, không phải mọi dòng.
- Một số run (PaddleOCR gốc) lệch nhỏ khi chạy lại trên GPU khác (42/50 khớp).

## 8. Kết luận và tái lập
Hệ thống tốt nhất là **PaddleOCR fine-tune không hậu xử lý** (test CER 0,246%, WER 1,20%, 91,56% dòng khớp hoàn toàn). Fine-tune trên dữ liệu đúng miền đem lại cải thiện lớn nhất; hậu xử lý bằng luật và LLM chỉ có ích khi OCR yếu. Lệnh chạy lại từng dòng bảng, công thức fine-tune và danh sách tệp nằm trong `README.md`; bảng cuối và kiểm tra rò rỉ trong `results/TABLE_FINAL.md`. Trọng số và dữ liệu không nằm trong git; khóa API chỉ đặt qua biến môi trường `DEEPSEEK_API_KEY`.

## Phân công sửa bản nền
| Phần | Người | Việc |
|---|---|---|
| 2, 3, 8 | Lực | Rà dữ liệu, phương pháp, kết luận; quyết định bản nộp |
| 4, 5 | Toàn | Đối chiếu số với `TABLE_FINAL.md` và `error-analysis.md` |
| 6 | Kiên | Điền kết quả demo ảnh thật, ảnh giao diện |
| Toàn bộ | Quang | Chọn định dạng (Word/LaTeX), dàn trang 5–6 trang, hình/bảng, xuất PDF |
