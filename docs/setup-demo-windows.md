# Dựng demo trên Windows (CPU, không cần GPU)

Mục tiêu: chụp trang sách → app tách dòng bằng **Paddle** → đọc bằng **VietOCR** → sửa dấu.
Mọi lệnh chạy trong **Git Bash** ở thư mục gốc repo (riêng bước mở app có lệnh PowerShell). Đã chạy thử hết các bước vào 12/2026.

Các môi trường:

| Môi trường | Dùng để | Ghi chú |
|---|---|---|
| `.venv` | test, lint, app với OCR giả | không có torch, Paddle |
| `envs/vietocr` | **chạy demo**: VietOCR (bước 2) + Paddle để tách dòng (bước 3) | thêm Paddle thì numpy hạ xuống 2.3.5 vì paddlex đòi `<2.4` |

## 0. Cần có
- Python 3.12, [uv](https://docs.astral.sh/uv/), Git Bash.
- Dữ liệu lớp ở `my-docs/data/data/` (để sửa dấu; không có thì app vẫn chạy, chỉ bỏ bước sửa dấu).

## 1. Môi trường chung `.venv` (test + OCR giả)
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt -r web/requirements.txt
.venv/Scripts/python.exe -m pytest -q -m "not gpu and not slow"
```

## 2. Cài VietOCR vào `envs/vietocr` (CPU)
Đã có `envs/vietocr` thì bỏ qua bước này, sang bước 3.

Thư mục `envs/vietocr/` có sẵn `requirements.txt` (trong git) nên `uv venv` từ chối tạo. Tạm dời file ra rồi đưa về (đừng dùng `--clear`, nó xoá luôn file):
```bash
mv envs/vietocr/requirements.txt req.tmp && rmdir envs/vietocr
uv venv envs/vietocr --python 3.12
mv req.tmp envs/vietocr/requirements.txt
uv pip install --python envs/vietocr/Scripts/python.exe \
  -r envs/vietocr/requirements.txt streamlit==1.68.0 \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```
Torch bản `+cpu` chạy được trên máy không có GPU NVIDIA. Lúc này app đã đọc được bằng VietOCR, nhưng tách dòng bằng cách cổ điển (hỏng với ảnh nền rối).

## 3. Thêm Paddle vào `envs/vietocr` (để tách dòng)
```bash
echo "numpy==2.3.5" > numpy-override.txt
uv pip install --python envs/vietocr/Scripts/python.exe \
  paddlepaddle==3.3.1 paddleocr==3.8.0 paddlex==3.8.0 --override numpy-override.txt
rm numpy-override.txt
```
- `paddlepaddle` là bản CPU (bản `paddlepaddle-gpu` cần GPU NVIDIA).
- `--override`: paddlex đòi numpy `<2.4`, còn `envs/vietocr/requirements.txt` ghim 2.5.5; hạ xuống 2.3.5 thì cả VietOCR lẫn Paddle đều chạy.
- Chỉ cần **phát hiện chữ** của Paddle (`TextDetection`); phần đọc vẫn là VietOCR.
- Kiểm tra (phải in `True`):
  ```bash
  PYTHONPATH=. envs/vietocr/Scripts/python.exe -c "from src.page.lines import paddle_available; print(paddle_available())"
  ```
- Lần đầu tách dòng, Paddle tự tải `PP-OCRv5_mobile_det` (~5 MB) về `~/.paddlex/`.

## 4. Trọng số VietOCR
**VietOCR gốc:** thư viện tự tải từ `vocr.vn` nhưng rất chậm (có thể treo hàng chục phút), và file tải dở vẫn bị dùng. Tải trước bằng curl:
```bash
curl -L -C - -o "$TEMP/vgg_transformer.pth.part" https://vocr.vn/data/vietocr/vgg_transformer.pth
sha256sum "$TEMP/vgg_transformer.pth.part"
# phải ra 380512193a8b6cbf6fad80deacdc9b6939d10d473d199892fc6408d13775ea59, rồi mới:
mv "$TEMP/vgg_transformer.pth.part" "$TEMP/vgg_transformer.pth"
```
**VietOCR fine-tune (đọc tốt hơn nhiều):** file `work/vietocr_ft/best.pth` không nằm trong git. Xin từ người đã train (sha256 trong README gốc) và chép vào đúng chỗ đó. Chưa có thì dùng VietOCR gốc.

## 5. Mở app
PowerShell, thư mục gốc repo. Gõ **đủ đường dẫn**: gõ `streamlit` trống sẽ chạy nhầm bản của `.venv` (lỗi `No module named 'torch'`).
```powershell
envs\vietocr\Scripts\streamlit.exe run web/app.py
```
Ở thanh bên:
- **Mô hình OCR:** "VietOCR fine-tune" (hoặc "VietOCR gốc").
- **Tách dòng:** "Tự động" (sẽ dùng Paddle; dòng chú thích dưới kết quả ghi rõ cách đã dùng).
- **Sửa dấu:** "Mặc định" với fine-tune, "Sửa mạnh" với OCR yếu.

Tải ảnh trang lên → bấm **Đọc**. Lần đầu tách dòng mất ~1 phút (khởi động Paddle), các lần sau ~1 s; OCR ~0,5 s/dòng trên CPU.

Mở trên điện thoại: cùng Wi-Fi, vào địa chỉ **Network URL** mà streamlit in ra, dùng ô "Ảnh trang sách" để chụp (ô camera trong app cần HTTPS nên thường không chạy trên điện thoại).

## 6. Chụp sao cho đúng
- Chụp thẳng từ trên xuống, trang chữ gần kín khung, đủ sáng; không để lộ trang bên cạnh (chữ trang bên bị ghép vào đầu dòng).
- Nghiêng tối đa ~5°. Nghiêng nhiều hơn, hai dòng sát nhau có thể bị gộp làm một.
- Trang hai cột: dòng của hai cột bị gộp (cả Paddle lẫn cổ điển).

## Lỗi thường gặp
| Thông báo | Nguyên nhân / cách sửa |
|---|---|
| `No module named 'torch'` | Đang chạy streamlit của `.venv`. Dùng `envs\vietocr\Scripts\streamlit.exe`. |
| "Không tìm thấy dòng chữ nào" | App đang tách dòng kiểu cổ điển (môi trường không có Paddle) trên ảnh nền rối. Làm bước 3 (thêm Paddle), hoặc cắt ảnh chỉ còn vùng chữ. |
| Treo lâu khi nạp VietOCR | Đang tự tải trọng số. Làm bước 4. |
| `uv venv` báo thư mục đã tồn tại | Thư mục có sẵn `requirements.txt` trong git. Đừng dùng `--clear` (xoá luôn file); tạm dời file ra, tạo venv, đưa file về. |
