# Giao diện demo: ảnh trang sách → văn bản

Tải ảnh hoặc chụp bằng camera một trang sách, bấm **Đọc**. Ứng dụng sẽ:
1. Tách trang thành các dòng (`src.page.lines.split_lines`).
2. Đưa từng dòng qua OCR rồi sửa dấu (`src.pipeline.run(path, model=...)`).
3. Hiện văn bản trước và sau khi sửa dấu, thời gian từng bước, ảnh trang có khung từng dòng, và nút tải file `.txt`.

Cách tách dòng và số liệu đo: [docs/research/page-lines.md](../docs/research/page-lines.md).

**Tách dòng:** Mặc định là *Tự động*. Nếu môi trường có `paddleocr`, app dùng bộ phát hiện chữ PaddleOCR; đây là cách được chọn vì đúng cả trên trang có hình và chú thích. Nếu không có, app lùi về cách cổ điển, chỉ đúng với trang một cột. Dòng chú thích dưới kết quả ghi rõ cách đã dùng. Lần đầu dùng Paddle sẽ tải mô hình `PP-OCRv5_mobile_det` (khoảng 5 MB) về `~/.paddlex/`.

## Chạy với OCR giả (không cần mô hình, chạy trên CPU)
Chạy từ thư mục gốc của repo:
```bash
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r web/requirements.txt
streamlit run web/app.py             # mở http://localhost:8501
```
Ở thanh bên, chọn **OCR giả**. OCR giả trả về một câu cố định, cố ý có sẵn lỗi dấu ("Ngưòi", "đoc"). Chọn chế độ sửa dấu **Sửa mạnh** sẽ thấy bước sửa đổi văn bản.

**Sửa dấu cần dữ liệu:** cần `my-docs/data/data/` (`vi_syllables.txt`, `vi_corpus.txt`, `labels.txt`) cùng `splits/`. Lần chạy đầu sẽ dựng bộ đệm `work/correct_cache.pkl` (mất khoảng vài chục giây). Nếu máy không có dữ liệu, ứng dụng báo cảnh báo rồi hiện văn bản OCR thô.

## Thay OCR giả bằng mô hình thật
Mô hình thật chạy trong môi trường riêng `envs/<tên>` (xem README gốc). Cài streamlit vào đúng môi trường đó, rồi chạy app bằng streamlit của môi trường ấy:
```bash
# VietOCR fine-tune (CER tốt nhất): trọng số ở work/vietocr_ft/best.pth hoặc VIETOCR_FT_WEIGHTS=<đường dẫn>
uv pip install --python envs/vietocr/bin/python streamlit==1.68.0   # chỉ streamlit: giữ pillow 13.0.0/numpy đã ghim của env
envs/vietocr/bin/streamlit run web/app.py
```
Trên Windows (PowerShell), đường dẫn là `Scripts\` thay cho `bin/`. Cách dựng `envs/vietocr` bản CPU xem README gốc, mục "Windows, không có GPU":
```powershell
uv pip install --python envs\vietocr\Scripts\python.exe streamlit==1.68.0
envs\vietocr\Scripts\streamlit.exe run web/app.py
```
Sau đó chọn **VietOCR fine-tune** ở thanh bên. Chưa có `work/vietocr_ft/best.pth` (không nằm trong git, xin từ người đã train hoặc train lại theo README gốc) thì chọn **VietOCR gốc**. Nếu nạp mô hình lỗi (thiếu thư viện hoặc trọng số), app báo lỗi rồi tạm dùng OCR giả.

`envs/vietocr` mặc định không có `paddleocr`, nên ở đó app tách dòng bằng cách cổ điển (hỏng với ảnh chụp nền rối: "Không tìm thấy dòng chữ nào"). Muốn tách dòng bằng Paddle *và* đọc bằng VietOCR thì cài thêm `paddlepaddle` (CPU), `paddleocr`, `paddlex` vào `envs/vietocr`, hạ numpy xuống 2.3.5 (paddlex đòi `<2.4`). Đã chạy thử trên Windows CPU (12/2026); lệnh từng bước: [docs/setup-demo-windows.md](../docs/setup-demo-windows.md).

Môi trường chỉ có Paddle (tách dòng bằng Paddle, đọc bằng **PaddleOCR gốc**) đã chạy thử đủ từ đầu đến cuối:
```bash
uv pip install --python envs/paddle/bin/python streamlit==1.68.0
envs/paddle/bin/streamlit run web/app.py      # chọn "PaddleOCR gốc", sửa dấu "Sửa mạnh"
```

## Dùng PaddleOCR fine-tune (OCR tốt nhất, T-15)
Mô hình `paddleocr_ft` (PP-OCRv6 small rec, test CER 0,00246) cần ba tệp suy luận `inference.json`, `inference.pdiparams`, `inference.yml` (không nằm trong git; xin từ người train). Đặt cả ba vào **một thư mục** `work/ft/infer/` (hoặc đặt `PADDLE_FT_DIR=<thư mục>`), kiểm `sha256sum inference.pdiparams` phải bắt đầu `bdfa4430`.
Cần môi trường có `paddleocr` (đủ với `envs/paddle` hoặc `envs/vietocr` đã cài Paddle theo [docs/setup-demo-windows.md](../docs/setup-demo-windows.md) bước 3; bản CPU chạy được, đã thử một mô hình trên CPU):
```bash
PADDLE_FT_DIR=work/ft/infer envs/paddle/bin/streamlit run web/app.py   # Windows: envs\paddle\Scripts\streamlit.exe, đặt biến bằng $env:PADDLE_FT_DIR="work\ft\infer"
```
Chọn **PaddleOCR fine-tune** ở thanh bên. Chế độ sửa dấu nên để *Mặc định* hoặc *Tắt* (mọi cấu hình sửa đều làm CER val của mô hình này xấu hơn, T-18b). Thiếu tệp thì app báo lỗi rõ và dùng OCR giả.

Muốn thêm một mô hình khác: viết `src/ocr/<tên>.py` có lớp `Model` với hàm `predict(paths) -> list[str]` (cùng hợp đồng với `benchmark/run.py`), rồi thêm một dòng vào `OCRS` trong `web/app.py`.

**Chế độ sửa dấu:**
- *Mặc định (T-18)*: cấu hình đã chốt cho VietOCR fine-tune. Gần như không đổi gì, vì trên mô hình này mọi cấu hình sửa đều làm CER val xấu đi.
- *Sửa mạnh (T-10)*: dùng cho OCR yếu như PaddleOCR gốc.
- *Tắt*: không sửa dấu.

## Mẹo khi chụp để demo
- Chụp thẳng, trang lấp gần kín khung hình, đủ sáng, không có bóng tay.
- Chỉnh nghiêng được tối đa ±5°.
- Trang **hai cột chữ** sẽ bị gộp dòng của hai cột, với cả hai cách tách dòng.
- Trang có hình hoặc chú thích đặt cạnh nhau: chỉ cách Paddle xử lý đúng.
- Trang sách cong mạnh ở gần gáy làm dòng bị uốn và có thể bị cắt sai. Nên ép phẳng trang khi chụp.
