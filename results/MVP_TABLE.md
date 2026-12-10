# MVP — kết quả trên TEST (n=3518)

| Hệ thống | CER | WER | Exact |
|---|---|---|---|
| PaddleOCR gốc (PP-OCRv6 medium) | 0.1345 | 0.5335 | 0.0338 |
| VietOCR (vgg_transformer) | 0.0376 | 0.1247 | 0.3877 |
| VietOCR + sửa dấu bằng luật | 0.0376 | 0.1234 | 0.3943 |

Tham số `correct()` đã chốt trên val: {'min_count': 2, 'lam': 1.5, 'margin': 14.0}. Không chỉnh theo test.

## Kiểm tra rò rỉ
- test ∩ train (đường dẫn ảnh): 0; test ∩ val: 0
- test ∩ train (nội dung nhãn trùng nguyên văn): 0
- sha256 splits/test.txt = 5fb895bf799f2998…; khớp meta.json của các run test: True
- corpus: 2357 dòng trùng nhãn val/test; rules.build đã loại 2357 dòng → khớp: True
- kết luận: ĐẠT

## Phân tích lỗi VietOCR trên val
- 2085/3518 dòng sai; trong đó 207 dòng chỉ sai hoa/thường
- 1262/5472 lỗi ký tự (23.1%) là thuần dấu (cùng chữ gốc, khác dấu): đó là phần tối đa bộ sửa dấu có thể sửa (tính cả đ↔d, dấu mũ/râu)
- chỉ riêng dấu thanh (sắc/huyền/hỏi/ngã/nặng): 931/5472 (17.0%)
## Tái chạy 50 mẫu mỗi dòng (benchmark/recheck.py, seed 13, đối chiếu predictions.csv)
- PaddleOCR gốc: 42/50 khớp; 8 mẫu lệch đúng 1 ký tự dấu (lô ghép khác nhau → padding GPU khác; sai lệch số học nhỏ, cho phép theo PLAN §5)
- VietOCR: 50/50 khớp
- VietOCR + luật: 50/50 khớp

## Ghi chú
Luật (tham số T-10) trên test: CER bằng VietOCR (0.0376), WER giảm nhẹ 0.1247 → 0.1234, exact tăng 0.3877 → 0.3943. Lợi ích rất nhỏ; trần của bộ sửa dấu thấp vì chỉ 17–23% lỗi ký tự là thuần dấu (xem phân tích trên; 623 của leader là định nghĩa hẹp hơn).
