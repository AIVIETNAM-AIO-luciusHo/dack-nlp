# DeepSeek-OCR trên 20 ảnh dòng tiếng Việt · Issue #35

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
