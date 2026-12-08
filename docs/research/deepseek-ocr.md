# DeepSeek-OCR trên 20 ảnh dòng tiếng Việt

## Trạng thái thử nghiệm #35

Máy chuẩn bị dữ liệu có AMD Radeon Graphics và PyTorch bản CPU. Chưa có lần suy luận CUDA nào trên 20 ảnh. CER, giây/ảnh, VRAM đỉnh, năm ví dụ OCR và khả năng chạy 4/8-bit hoặc trên RTX 3050 6 GB đang chờ đo.

Ưu tiên thử trên GPU Kaggle hoặc Colab trước. Bộ suy luận chính thức dùng CUDA và autocast BF16. Ghi tên GPU thực tế cho mỗi lần thử. Kết luận về máy nhóm cần một lần chạy trực tiếp trên RTX 3050. [Mã suy luận của DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-OCR/blob/9f30c71f441d010e5429c532364a86705536c53a/modeling_deepseekocr.py)

## Tái lập

Dùng bản DeepSeek-OCR gốc, revision `9f30c71f441d010e5429c532364a86705536c53a`. Chạy từ gốc repo trong môi trường Linux GPU riêng, Python 3.12, với driver hỗ trợ CUDA 11.8. Lệnh dưới đây chọn attention `eager` để thử trên nhiều loại GPU và tránh bước biên dịch FlashAttention. Cấu hình Small dùng ảnh 640 × 640, tắt crop, prompt văn bản thuần và batch size 1. [Model card](https://huggingface.co/deepseek-ai/DeepSeek-OCR/tree/9f30c71f441d010e5429c532364a86705536c53a)

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install transformers==4.46.3 tokenizers==0.20.3 accelerate==1.6.0 bitsandbytes==0.45.5 einops addict easydict matplotlib pillow
nvidia-smi
DATA=archive/data/data  # trên Kaggle/Colab, đổi thành thư mục chứa labels.txt và images/
for mode in bf16 8bit 4bit; do
  python -m benchmark.deepseek_probe --data "$DATA" --mode "$mode"
done
```

Mỗi cấu hình chạy trong tiến trình riêng trên GPU 0, dùng đúng 20 đường dẫn đầu của `splits/val.txt`. Có thể gắn riêng 20 ảnh này cùng 20 dòng nhãn tương ứng, giữ nguyên đường dẫn tương đối. Giữ nguyên thứ tự mẫu giữa các máy.

## Đọc kết quả

Mỗi lần chạy ghi một thư mục riêng trong `results/`. Khi đọc đủ 20 ảnh, `metrics.json` chứa CER mức corpus sau chuẩn hóa NFC, thời gian trung bình (gồm lần suy luận đầu, đã đồng bộ CUDA, loại thời gian nạp mô hình) và mức bộ nhớ GPU đỉnh PyTorch cấp phát/giữ chỗ từ khi bắt đầu nạp mô hình, tính bằng MiB. Driver và thư viện ngoài bộ cấp phát PyTorch có thể dùng thêm VRAM.

`predictions.csv` chứa cả 20 kết quả. Trường `examples` trong `metrics.json` chọn tối đa hai dòng khớp hoàn toàn rồi bổ sung các dòng sai và các dòng còn lại cho đủ năm ví dụ. Khi một chế độ lỗi, xem GPU, phiên bản và lỗi trong `meta.json`. CER chỉ có ý nghĩa khi chạy hết mẫu. Dùng số đo này để ước lượng thời gian chạy split lớn hơn. Bảng CER cuối kỳ cần kết quả trên test riêng.
