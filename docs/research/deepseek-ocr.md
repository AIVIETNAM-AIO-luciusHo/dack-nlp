# DeepSeek-OCR trên ảnh dòng tiếng Việt

## T-20 · Đánh giá trên toàn bộ val và test

Trên **3.518 ảnh test**, DeepSeek-OCR FP16 đạt **CER 6,77%**. Cùng tập test, VietOCR gốc đạt 3,76% và PaddleOCR gốc đạt 13,45%. CER của DeepSeek-OCR cao hơn VietOCR 3,01 điểm phần trăm và thấp hơn PaddleOCR 6,68 điểm phần trăm. [VietOCR](../../results/vietocr-test-20261207-221055/metrics.json) · [PaddleOCR](../../results/paddleocr_orig-test-20261206-215646/metrics.json)

### Chọn cấu hình trên validation

Bốn lần chạy dùng cùng 200 đường dẫn đầu tiên trong `splits/val.txt`, mỗi ảnh một lần cho từng cấu hình, trên một Tesla T4. Tất cả prompt bắt đầu bằng token `<image>` và một ký tự xuống dòng. Bảng ghi phần prompt sau tiền tố đó. Mọi cấu hình đều dùng FP16, tắt crop và giữ nguyên chuỗi do hàm suy luận trả về. [Danh sách 200 ảnh và kết quả chọn cấu hình](../../results/deepseek-ocr-val-20261210-224250/meta.json)

| Prompt | base_size = image_size | CER trên 200 ảnh |
|---|---:|---:|
| `Free OCR.` | 640 | 525,52% |
| `Free OCR.` | 1024 | **7,50%** |
| `OCR this image.` | 1024 | 9,22% |
| `<\|grounding\|>OCR this image.` | 1024 | 159,18% |

CER có thể vượt 100% khi khoảng cách chỉnh sửa lớn hơn tổng số ký tự nhãn, chẳng hạn khi mô hình sinh thêm văn bản. Notebook chọn CER thấp nhất rồi cố định prompt `Free OCR.` và kích thước 1024 cho cả hai tập. ZIP chứa một run toàn bộ val, tiếp theo là một run toàn bộ test.

| Tập | Ảnh | CER | WER | Dòng khớp hoàn toàn | Giây/ảnh | VRAM đỉnh PyTorch | Lỗi suy luận |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Val](../../results/deepseek-ocr-val-20261210-224250/metrics.json) | 3.518 | 6,60% | 12,56% | 38,35% | 0,958 | 6.928,3 MiB | 0 |
| [Test](../../results/deepseek-ocr-test-20261210-233902/metrics.json) | 3.518 | 6,77% | 13,18% | 35,84% | 0,968 | 6.928,3 MiB | 0 |

[Notebook Kaggle](deepseek-full.ipynb) kiểm tra danh sách ảnh theo commit lưu trong metadata, ghi checkpoint mỗi 200 ảnh và chấm bằng `src.eval.metrics.all_metrics` sau chuẩn hóa NFC. Thời gian là trung bình suy luận theo block có đồng bộ CUDA. VRAM là mức cấp phát đỉnh do PyTorch đo. Dataset riêng tư cần chứa `images/`, `labels.txt` và `splits/{val,test}.txt`, ở dạng đã giải nén hoặc trong `deepseek-val-test.zip`.

### Ví dụ lỗi trên test

`predictions.csv` có ba cột `path,label,prediction`, cùng định dạng với các run khác trong `results/`; có thể tái tính CER bằng `src.eval.metrics`.

| Mã ảnh | Lỗi quan sát được |
|---|---|
| 000018.jpg | Đổi dấu ở hai âm tiết liên tiếp |
| 000040.jpg | Nhận một chữ thành hai ký tự và làm mất dấu |
| 000048.jpg | Nhầm thanh hỏi và thanh huyền |
| 000115.jpg | Đổi cả phụ âm đầu lẫn thanh điệu |
| 002857.jpg | Sinh biểu thức toán thay cho một cụm chữ ngắn |
| 003353.jpg | Thay gạch nối bằng khoảng trắng |

## P-03 · Thử khả thi trên 20 ảnh validation (#35)


**Khuyến nghị chạy FP16 trên Kaggle T4 cho tập con.** Trong lần thử này, mô hình đọc được cả 20 ảnh nhưng không dòng nào khớp hoàn toàn. Mẫu gồm 20 đường dẫn đầu của tập validation, theo thứ tự lưu trong split. Đây là phép thử khả thi, chưa đủ để suy rộng CER cho toàn tập test.

| Chế độ | Kết quả trên một Tesla T4 | CER | Giây/ảnh | VRAM đỉnh PyTorch |
|---|---|---:|---:|---|
| FP16 | 20/20 ảnh | 44.60% | 0.874 | 6594.8 MiB cấp phát, 6686 MiB giữ chỗ |
| 8-bit | bitsandbytes dừng tại phép nhân int8 do số chiều ma trận | — | — | — |
| 4-bit | Lỗi `masked_scatter_` khi ghép embedding ảnh và chữ, hai tensor có kiểu Half và Float | — | — | — |

Thiết lập Kaggle có hai T4, mỗi GPU 15.360 MiB. Notebook dùng GPU 0. Bộ nhớ cấp phát đỉnh của FP16 vượt 6.144 MiB của RTX 3050 6 GiB khoảng 451 MiB. Vì vậy nhóm nên dùng T4 cho cấu hình đã đo. Chưa chạy trực tiếp trên RTX 3050. Hai phép thử lượng tử hóa gặp lỗi tương thích trong cấu hình này trước khi có kết quả CER.

CER bằng 351 phép sửa ký tự trên 787 ký tự tham chiếu sau chuẩn hóa NFC. WER đạt 87.57%. Thời gian gồm lần suy luận đầu, có đồng bộ CUDA và loại thời gian tải mô hình. Bộ nhớ đỉnh tính từ lúc bắt đầu nạp trọng số và chỉ bao gồm phần PyTorch theo dõi. [Số đo FP16](../../results/deepseek-ocr-val20-fp16-20261208-181031-098089/metrics.json) · [20 dự đoán](../../results/deepseek-ocr-val20-fp16-20261208-181031-098089/predictions.csv)

Để kiểm tra lại CER, ghép cột `path` của CSV trong repo với nhãn tương ứng trong `labels.txt` của lớp rồi gọi `src.eval.metrics.cer(nhãn, dự_đoán)` theo thứ tự của CSV. Notebook lưu cả cột nhãn trong ZIP kết quả riêng của người chạy.

## Năm ví dụ FP16

| Ảnh | Nhãn | DeepSeek-OCR |
|---|---|---|
| 000001.jpg | Qua ngoại 40 tuổi sấp đi mới xứng tâm (vừa lòng). Ngoại | Ởa ngoài đá trời sạp đi mới xung tâm (tra lòng), Nơơ |
| 000025.jpg | khiến người gạt lụy mà cười, vả đặng tài lợi tự nhiên, | "Khiến người quá tụy mùa cười, và chẳng khí tới tư nhừa." |
| 000029.jpg | là sách thuật-học, lý-học, chuyên về chủ-nghĩa bốc-phệ, | Ở sao thường được lấy lọc, chưa trên các cơ sở phát hiện được |
| 000041.jpg | nghĩ điều chi. Đầu dủ sẽ gật. Tiếng khê, mắt né | Nghĩ đi đâu còn: = Đâu còn sợ cát, = Tưởng khác, mất lẽ = |
| 000046.jpg | thật biết dễ làm. Bằng nói chẳng cầu thầy, đạo đã | Ở đây biết đẻ lừa. Đồng ruột chăng câu thảy, dạo đó |

## Tái lập trên Kaggle

Import [notebook đã chạy](deepseek-t4.ipynb), gắn dataset riêng chứa `deepseek-val20.zip`, bật Internet, chọn GPU T4 rồi chạy các ô theo thứ tự. Notebook giữ bản DeepSeek-OCR gốc ở revision `9f30c71f441d010e5429c532364a86705536c53a`, chuyển các phép ép BF16 trong bản sao mã suy luận sang FP16 và dùng eager attention. Chế độ Small sử dụng ảnh 640 × 640, batch 1, tắt crop và prompt `<image>\nFree OCR.`. Mỗi cấu hình chạy trong một tiến trình riêng. Ô cuối tạo `issue35-results.zip`.

Để tạo lại ZIP đầu vào, chạy đoạn Python sau từ gốc repo ở commit `0b1ebcd` với bộ dữ liệu lớp đã giải nén.

```python
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from benchmark.run import load_split

data = Path("archive/data/data")
paths, labels = load_split(data, "splits", "val", 20)
with ZipFile("deepseek-val20.zip", "w", ZIP_DEFLATED) as bundle:
    for name in ("benchmark/__init__.py", "benchmark/run.py", "benchmark/deepseek_probe.py",
                 "src/__init__.py", "src/eval/__init__.py", "src/eval/metrics.py", "splits/val.txt"):
        bundle.write(name, name)
    bundle.writestr("data/labels.txt", "".join(f"{p}\t{r}\n" for p, r in zip(paths, labels)))
    for path in paths:
        bundle.write(data / path, "data/" + path)
```
