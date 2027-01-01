# Chính sách bảo mật

Đây là đồ án môn học (OCR tiếng Việt), không phải sản phẩm chạy thật.

## Báo lỗ hổng
Dùng tab **Security → Report a vulnerability** của repo (báo riêng tư), hoặc liên hệ trưởng nhóm qua GitHub.

## Lưu ý
- Không commit khóa API (DeepSeek chỉ qua biến môi trường `DEEPSEEK_API_KEY`).
- Cảnh báo Pillow `ImageMath` (GHSA-rr9w-vmjp-9cg9) đã đóng: mã dự án không dùng `ImageMath`, chưa có bản vá.
