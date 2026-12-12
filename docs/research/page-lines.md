# Tách ảnh trang thành ảnh dòng · Issue #34 (T-33)

**Chọn bộ phát hiện chữ của PaddleOCR (`PP-OCRv5_mobile_det`), chạy trên ảnh đã chỉnh nghiêng.** Đây là cách chính trong `split_lines`. Nếu môi trường không có `paddleocr`, `split_lines` lùi về cách cổ điển (nhị phân hóa + chiếu ngang).

Lý do chọn:
- Trên 40 trang ghép chưa từng dùng để chỉnh tham số, Paddle tách đúng **548/548 dòng, 40/40 trang**. Cách cổ điển đúng 547/548 dòng, 36/40 trang.
- Trên trang quét thật có hình và chú thích đặt cạnh nhau, Paddle tách đúng mọi dòng chữ. Cách cổ điển hỏng hoàn toàn.
- Đổi lại, Paddle chậm hơn: khoảng 1,5 s/trang trên CPU, so với khoảng 0,5 s của cách cổ điển. Ngoài ra Paddle cần `paddleocr` trong môi trường.

| Cách (bộ s3: 40 trang, 548 dòng, chưa dùng để chỉnh) | Dòng đúng | Thiếu | Thừa | Trang đúng hoàn toàn | Giây/trang (CPU) |
|---|---:|---:|---:|---:|---:|
| **PaddleOCR `PP-OCRv5_mobile_det` + chỉnh nghiêng** (chọn) | **548** | **0** | **0** | **40/40** | 1,43 |
| PaddleOCR `PP-OCRv5_server_det` + chỉnh nghiêng | chưa đo¹ | | | | — |
| Cổ điển: Bradley + chỉnh nghiêng + chiếu ngang (dự phòng) | 547 | 1 | 3 | 36/40 | 0,4–0,6 |
| PaddleOCR `PP-OCRv5_mobile_det`, không chỉnh nghiêng | 495 | 53 | 2 | 27/40 | 0,86 |
| PaddleOCR `PP-OCRv5_server_det`, không chỉnh nghiêng | 495 | 53 | 3 | 27/40 | 16,3 |

¹ Lượt đo bị dừng giữa chừng vì máy thiếu bộ nhớ. Khi không chỉnh nghiêng, server và mobile cho kết quả gần như trùng nhau (cùng 495 dòng đúng), nên mình chọn bản mobile, nhanh hơn khoảng 10 lần. Đo lại bằng `PADDLE_DET=PP-OCRv5_server_det` (xem mục Tái lập).

Máy đo: Intel Core i5-1240P, chỉ dùng CPU, Windows 11, paddlepaddle 3.3.1, paddleocr 3.8.0. Thời gian tính cho mỗi trang, không gồm lần nạp mô hình đầu. Các lượt chạy song song với nhau thì cho thời gian dao động.

## Cách dựng dữ liệu thử

Bộ dữ liệu của lớp chỉ có ảnh **một dòng**, nên mình ghép các ảnh dòng thành trang. Script là `benchmark/page_lines.py make`. Ảnh dòng chỉ lấy từ **val**, không dùng ảnh nào của test. Ảnh trang và kết quả nằm ở `work/`, không commit.

- Ảnh dòng trong dữ liệu đến từ nhiều cuốn sách: cỡ chữ chênh nhau 3–4 lần, mỗi dải có màu giấy riêng. Ghép thẳng thì không giống trang sách nào. Vì vậy mỗi dòng được **đưa về cùng chiều cao chữ** (24, 32 hoặc 44 px tùy trang) và **cùng màu giấy** (giấy ngả vàng chọn ngẫu nhiên).
- Mỗi trang có 8–18 dòng. Có 4 kiểu trang, mỗi kiểu chiếm 1/4 số trang:
  - `clean`: khoảng cách dòng 6–20 px; dòng đầu là tiêu đề cỡ chữ gấp 1,6 lần.
  - `tight`: khoảng cách dòng 0–3 px, dòng gần chạm nhau.
  - `skew`: như `clean`, xoay ±2–4°.
  - `photo`: phóng 1,6 lần, xoay ±1–2°, ánh sáng tối dần về một phía (còn 55%), nhiễu Gauss σ=8, làm mờ nhẹ. Kiểu này giả lập ảnh chụp điện thoại.
- **Tiêu chí đúng:** một hộp dự đoán "đúng" nếu tâm của nó cách tâm một dòng đáp án dưới nửa chiều cao dòng, theo chiều dọc. Mỗi dòng đáp án chỉ ghép với một hộp. Dòng *thiếu* là dòng đáp án không có hộp nào ghép. Hộp *thừa* là hộp không ghép với dòng đáp án nào.

Có bốn bộ trang, dựng với seed khác nhau. Mình ghi rõ bộ nào đã được dùng để chỉnh cách cổ điển:

| Bộ | Trang / dòng | Vai trò | Cổ điển | Paddle mobile + chỉnh nghiêng |
|---|---|---|---|---|
| seed 0 | 12 / 152 | chỉnh tham số, sửa lỗi | 152 đúng, 0 thừa, 12/12 trang | 152 đúng, 1 thừa, 11/12 trang |
| seed 1 | 40 / 515 | xem lỗi, sửa 2 lượt | 515 đúng, 1 thừa, 39/40 trang | 515 đúng, 0 thừa, 40/40 trang |
| seed 2 | 40 / 510 | xem lỗi, sửa 1 lượt | 508 đúng, 2 thiếu, 2 thừa, 36/40 trang | 510 đúng, 0 thừa, 40/40 trang |
| **seed 3** | **40 / 548** | **chưa dùng để chỉnh: số báo cáo** | 547 đúng, 1 thiếu, 3 thừa, 36/40 trang | 548 đúng, 0 thừa, 40/40 trang |

Bộ seed 3, chia theo kiểu trang (dòng đúng / dòng thật):

| Cách | clean | tight | skew | photo |
|---|---|---|---|---|
| Paddle mobile + chỉnh nghiêng | 149/149 | 133/133 | 143/143 | 123/123 |
| Cổ điển | 149/149 | 133/133 (1 thừa) | 142/143 (1 thừa) | 123/123 (1 thừa) |
| Paddle mobile, không chỉnh nghiêng | 149/149 | 133/133 | **93/143** | 120/123 |

## Ảnh trang thật

Mình chưa có ảnh trang sách chụp bằng điện thoại. Thay vào đó, mình thử trên một trang sách **quét** in tiếng Việt (tài liệu sắc phong, khổ 3312×2336, không commit). Số dòng thật được đếm bằng mắt.

| Ảnh | Dòng thật | Cổ điển | Paddle mobile + chỉnh nghiêng |
|---|---:|---|---|
| Cột chữ bên phải, nửa trên (cắt riêng, một cột) | 21 | 21 đúng | 21 đúng |
| Cột chữ bên phải, nửa dưới (cắt riêng, một cột) | 23 | 23 đúng, 1 thừa (đường kẻ chú thích ở mép dưới) | 23 đúng |
| Cả trang: hai ảnh lớn (có chữ Hán dọc) đặt cạnh cột chữ, tiêu đề, chú thích, chân trang | 47 | **hỏng**: 9 hộp, ảnh và nhiều dòng chữ bị gộp chung | 47 đúng, bỏ qua chữ Hán trong ảnh |

Chạy hết chuỗi trên cột nửa trên trong cùng môi trường Paddle (tách dòng bằng Paddle, nhận dạng bằng PaddleOCR gốc): ra 21 dòng đúng thứ tự. Tách dòng mất 1,1 s, nhận dạng mất 34 s trên CPU. PaddleOCR gốc làm rơi nhiều chữ có dấu ("Sc chi Hưng Yên tinh, Kim Đng huyn"), khớp với CER val 0,133 đã đo ở T-08. Lỗi này thuộc bộ nhận dạng, không phải bước tách dòng.

## Hai cách đã thử

**(a) PaddleOCR `TextDetection`** (`find_lines(..., "paddle")`). Bộ phát hiện trả về đa giác của từng vùng chữ. Các vùng chồng nhau theo chiều dọc hơn 50% chiều cao (lấy theo vùng thấp hơn) được gộp thành một dòng (`group_rows`). Trước khi phát hiện, ảnh được xoay thẳng bằng chính hàm ước lượng góc nghiêng của cách cổ điển.

Không xoay trước thì mỗi đa giác vẫn đúng, nhưng hộp thẳng trục bao quanh một dòng nghiêng lại phủ sang dòng kề. Khi đó bước gộp nhập hai dòng làm một: cả hai bộ server và mobile đều chỉ còn 93/143 dòng trên trang `skew`. `PP-OCRv5_mobile_det` cho kết quả như `server_det` mà nhanh hơn khoảng 10 lần trên CPU, nên chọn bản mobile. Đổi bộ phát hiện bằng biến môi trường `PADDLE_DET`.

Trên Windows, CPU, paddle 3.3 phải tắt oneDNN (`enable_mkldnn=False`). Nếu không, sẽ gặp lỗi `ConvertPirAttribute2RuntimeAttribute not support`.

**(b) Cổ điển** (`find_lines(..., "classic")`), chỉ cần numpy và Pillow:
1. Thu nhỏ ảnh để cạnh dài nhất 1600 px.
2. Nhị phân hóa ngưỡng cục bộ kiểu Bradley: điểm được coi là mực nếu tối hơn 15% so với trung bình cửa sổ quanh nó. Cách này chịu được ánh sáng không đều.
3. Thử góc xoay từ −5° đến +5°, bước 0,5°. Chọn góc làm hồ sơ chiếu ngang "nhọn" nhất, tức tổng bình phương sai phân lớn nhất.
4. Xóa vệt mực dài: vệt dọc dài hơn 2,5 dòng (mép trang, bóng gáy sách) và vệt ngang dài hơn max(10 dòng, 30% bề rộng) (viền trang, đường kẻ).
5. Chiếu ngang. Đoạn thấp nằm sát dòng kề được gộp vào dòng đó; đây là dấu thanh hay dấu mũ tách khỏi thân chữ, kể cả tầng dấu của tiêu đề cỡ lớn, so theo chiều cao của chính dòng kề. Đoạn cao bất thường được tách tại cực tiểu rõ của hồ sơ chiếu, và không được cắt ra lát mỏng hơn 0,6 dòng.
6. Cắt mỗi dòng theo bề rộng có mực, bỏ cụm đốm nhiễu, thêm lề 15%.

Những lỗi đã gặp và đã sửa trong lúc chỉnh trên seed 0–2:
- Tiêu đề lớn bị chặt thành nhiều lát.
- Dòng chú thích cỡ nhỏ bị coi là dấu rồi bị bỏ.
- Tầng dấu của tiêu đề bị tách thành một dòng riêng.
- Mép trang tối ở ảnh chụp kéo hộp dòng ra tận mép ảnh.
- Nét đậm đứng (như "l", "I") bị lọc nhầm như mép trang.

## Giới hạn đã thấy

- **Nhiều cột chữ** (cả hai cách): `group_rows` gộp các vùng cùng hàng, không xét khoảng cách ngang. Vì vậy hai cột chữ cạnh nhau sẽ thành một dòng chứa chữ của cả hai cột, và thứ tự đọc bị sai. Trang ở trên chỉ đúng nhờ cột bên trái là ảnh, không có chữ ngang. Sách thường một cột thì không bị. Muốn xử lý được, cần thêm bước tách cột: gom theo khoảng trắng dọc rồi đọc hết cột trái mới sang cột phải.
- **Cách cổ điển hỏng khi có hình hoặc nhiều cột:** hình bị coi là một khối mực lớn. Chỉ nên dùng nó khi không có Paddle, cho trang một cột thuần chữ.
- **Cách cổ điển bỏ dòng quá ngắn:** dòng chỉ có 1–2 chữ cái ("KỴ", "LỴ") ít mực tới mức bị lọc như đốm nhiễu. Đường kẻ ngắn (kẻ chú thích chiếm khoảng 1/4 bề rộng) thì vẫn ra thành một dòng thừa.
- **Nghiêng quá ±5°:** ngoài khoảng dò góc. Trang cong mạnh gần gáy sách thì một góc xoay chung không làm thẳng hết các dòng.
- **Chưa đo trên ảnh chụp điện thoại thật.** Kiểu `photo` chỉ là giả lập; ánh sáng, phối cảnh và độ mờ ở ảnh thật sẽ khác. Trước buổi demo nên chụp khoảng 10 trang, chạy `eval --save` rồi xem ảnh có vẽ hộp dòng để kiểm tra bằng mắt.
- **Dòng sát nhau** (cách cổ điển): hộp dòng có lề 15% nên có thể ăn vào phần dấu hoặc chân chữ của dòng kề. Lỗi này không đổi số dòng, nhưng có thể làm OCR đọc thêm ký tự rác.

## Tái lập

```bash
python -m benchmark.page_lines make --n 40 --seed 3 --out work/pages_s3          # cần my-docs/data/data và splits/val.txt
python -m benchmark.page_lines eval --pages work/pages_s3 --method classic       # .venv (numpy + Pillow)
PYTHONPATH=. envs/paddle/bin/python -m benchmark.page_lines eval --pages work/pages_s3 --method paddle   # cần paddleocr
# thêm --save work/out để lưu ảnh có vẽ hộp dòng; --pages <thư mục ảnh thật> (không cần .json) để xem bằng mắt
```
Các bộ khác dùng `--n 12 --seed 0`, `--n 40 --seed 1` và `--n 40 --seed 2`. Muốn so bản server thì đặt `PADDLE_DET=PP-OCRv5_server_det`. Cách đo không chỉnh nghiêng (dòng 4–5 của bảng đầu) chạy trên commit `6a7f55f`, khi đó benchmark còn gọi Paddle trực tiếp, chưa xoay ảnh trước.
