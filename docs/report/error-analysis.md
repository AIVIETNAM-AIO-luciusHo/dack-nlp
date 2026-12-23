# Phân tích lỗi OCR tiếng Việt trên ảnh dòng

Năm run OCR trên cùng **3.518 dòng test, 153.117 ký tự nhãn**. Hai dòng hậu xử lý dùng lại dự đoán đã lưu. Chọn PaddleOCR FT theo val (CER 0,214%). FT là fine-tune. Tổng số phép sửa chia cho số ký tự nhãn cho CER mức corpus.

| Hệ thống / nguồn | Thanh | Mũ/râu/đ | Hoa | Thiếu | Thừa | Ký hiệu | Khác | Tổng | CER |
|---|---|---|---|---|---|---|---|---|---|
| [PaddleOCR gốc](../../results/paddleocr_orig-test-20261206-215646/predictions.csv) | 3082 | 4096 | 21 | 9261 | 248 | 375 | 3517 | 20600 | 13.45% |
| [PaddleOCR FT](../../results/paddleocr_ft-test-20261219-234630/predictions.csv) | 138 | 45 | 3 | 41 | 44 | 53 | 53 | 377 | 0.25% |
| [VietOCR gốc](../../results/vietocr-test-20261207-221055/predictions.csv) | 912 | 249 | 1134 | 1117 | 1248 | 733 | 369 | 5762 | 3.76% |
| [VietOCR FT](../../results/vietocr_ft-test-20261209-225913/predictions.csv) | 161 | 50 | 4 | 37 | 89 | 93 | 67 | 501 | 0.33% |
| [DeepSeek-OCR](../../results/deepseek-ocr-test-20261210-233902/predictions.csv) | 2124 | 857 | 73 | 286 | 5655 | 337 | 1041 | 10373 | 6.77% |
| [PaddleOCR FT + luật T-18](../../results/paddleocr_ft-test-20261219-234630/predictions.csv) | 138 | 45 | 3 | 41 | 44 | 53 | 53 | 377 | 0.25% |
| [PaddleOCR gốc + luật T-10](../../results/paddleocr_orig-test-20261206-215646/predictions.csv) | 3100 | 3380 | 33 | 9261 | 248 | 374 | 2610 | 19006 | 12.41% |

1. **PaddleOCR.** Sau fine-tune, số ký tự thiếu giảm từ 9.261 xuống 41, lỗi mũ/râu/đ từ 4.096 xuống 45. So cùng mã ảnh, 3.385 dòng giảm và 2 dòng tăng khoảng cách chỉnh sửa.

2. **VietOCR.** Sau fine-tune, lỗi hoa/thường giảm từ 1.134 xuống 4, ký tự thiếu từ 1.117 xuống 37; 2.048 dòng tốt lên và 69 dòng xấu đi. Lỗi thuần thanh hoặc mũ/râu/đ chiếm 1.161/5.762 (20,1%) ở bản gốc. Riêng nhóm dài hơn 60 ký tự có 592 ký tự thừa và 90 ký tự thiếu. Chỉ từ CSV khó quy mọi lỗi dòng dài cho bước đổi kích thước ảnh.

3. **DeepSeek-OCR.** Có 5.655 phép chèn trên 10.373 lỗi. Riêng `images/041316.jpg` đóng góp 4.071 phép chèn. Có 7 dòng chứa nhiều dấu ngoặc kép hơn nhãn (đếm các dấu thẳng, cong và « »), 0 dự đoán rỗng sau khi bỏ khoảng trắng. Ảnh `002857.jpg` bị đọc thành biểu thức toán thay cho cụm chữ ngắn.

4. **Sửa bằng luật.** Trên PaddleOCR FT, T-18 giữ nguyên toàn bộ 3.518 dòng sau NFC. Đối chứng T-10 trên PaddleOCR gốc cải thiện 1.178 dòng và làm xấu 364 dòng. Lỗi mũ/râu/đ giảm ròng 716, nhưng lỗi thanh tăng 18 và hoa/thường tăng 12. Số lỗi ròng có thể che mất các thay đổi ngược chiều trên từng dòng.

5. **Sửa bằng LLM.** Chưa có cặp dự đoán trước/sau trên test của #57 trong main tại `27ac45349`. Thử nghiệm riêng trên **10 câu val gây lỗi thủ công** có CER đầu vào 15,51%, sau sửa vượt 1.300% khi mô hình sinh thêm lời giải thích. Chưa thể định lượng số dòng test được sửa hoặc bị làm sai bằng cấu hình LLM cuối. [Thử nghiệm val](../research/llm-correction.md) · [Run đang chờ ở #57](https://github.com/AIVIETNAM-AIO-luciusHo/dack-nlp/issues/57)

**Cách đếm.** Chuẩn hóa NFC, căn chỉnh Levenshtein theo ký tự. Khi hòa chi phí, truy vết ưu tiên đường chéo, rồi thiếu, rồi thừa. Hai cột thiếu/thừa bao gồm cả dấu câu; cột ký hiệu chỉ tính phép thay có ít nhất một ký tự ngoài chữ/số (gồm khoảng trắng). Thay đổi chỉ về thanh, hình dạng hoặc hoa/thường được đếm riêng; đổi chữ gốc, số hoặc nhiều đặc điểm cùng lúc vào nhóm khác. Một ảnh có thể có nhiều loại lỗi. Cách phá hòa có thể đổi phân bố giữa các cột nhưng vẫn cho cùng tổng CER.

**Tái lập.** Chạy từ gốc repo, đổi đường dẫn thành nguồn tương ứng trong bảng. Với hai dòng luật, thêm `--rules T10` hoặc `--rules T18` cùng `--data my-docs/data/data`. T-10 dùng min_count=2, lam=1.5, margin=14; T-18 dùng PARAMS ở commit trên. Các tham số và nhóm lỗi được giữ cố định từ val.

```bash
python -m benchmark.error_analysis results/paddleocr_ft-test-20261219-234630/predictions.csv
```

<details><summary>PaddleOCR gốc · số lỗi theo độ dài nhãn và 10 ví dụ test</summary>

| Ký tự nhãn | Số dòng | Thanh | Mũ/râu/đ | Hoa | Thiếu | Thừa | Ký hiệu | Khác |
|---|---|---|---|---|---|---|---|---|
| ≤20 | 551 | 235 | 281 | 6 | 272 | 26 | 56 | 169 |
| 21–40 | 659 | 480 | 577 | 7 | 1156 | 60 | 52 | 491 |
| 41–60 | 1686 | 1633 | 1978 | 7 | 5289 | 133 | 190 | 1831 |
| >60 | 622 | 734 | 1260 | 1 | 2544 | 29 | 77 | 1026 |

| Ảnh | Nhãn | Dự đoán | Phép sửa |
|---|---|---|---|
| 005328.jpg | - Mão Cầu, III, 351 | - Mão Câu, III, 351 | Thanh ×1 |
| 000144.jpg | Thóa lưu tinh | Thóa luu tinh | Mũ/râu/đ ×1 |
| 020736.jpg | TÀU LÊN RÕ RÀNG, KHÔNG | TÀU LÊn RÕ RÀNG, KHÔNG | Hoa ×1 |
| 000433.jpg | hiệu riêng. | hiu riêng. | Thiếu ×1 |
| 050961.jpg | là mái | làmái. | Thiếu ×1, Thừa ×1 |
| 001167.jpg | S.C.T, 25 | S.C.T.2-5 | Ký hiệu ×3 |
| 005151.jpg | Liên Cảng, II, 43 | Liên Cǎng, II, 43 | Khác ×1 |
| 000018.jpg | Nhổ phung sao giá biết bao lổi lầm. | Nho phung sao giá biet bao lôi lâm. | Thanh ×2, Khác ×2 |
| 000040.jpg | m-đình-Long. | n-dinh-Long. | Thanh ×1, Mũ/râu/đ ×1, Khác ×1 |
| 000048.jpg | Muốn cho trưởng thọ chở vào thị phi. | Mun cho trưòng tho chó vào thi phi. | Thanh ×2, Thiếu ×1, Khác ×2 |

</details>

<details><summary>PaddleOCR FT · số lỗi theo độ dài nhãn và 10 ví dụ test</summary>

| Ký tự nhãn | Số dòng | Thanh | Mũ/râu/đ | Hoa | Thiếu | Thừa | Ký hiệu | Khác |
|---|---|---|---|---|---|---|---|---|
| ≤20 | 551 | 8 | 2 | 1 | 10 | 9 | 15 | 0 |
| 21–40 | 659 | 26 | 9 | 2 | 4 | 11 | 13 | 15 |
| 41–60 | 1686 | 77 | 17 | 0 | 17 | 18 | 25 | 33 |
| >60 | 622 | 27 | 17 | 0 | 10 | 6 | 0 | 5 |

| Ảnh | Nhãn | Dự đoán | Phép sửa |
|---|---|---|---|
| 000460.jpg | mình đủ làm thầy người, mà xem người như | mình đũ làm thầy người, mà xem người như | Thanh ×1 |
| 000115.jpg | cái vong đó, thì tự nhiên phải để riêng cái vong đó ra mà | cái vong đó, thì tự nhiên phải dể riêng cái vong đó ra mà | Mũ/râu/đ ×1 |
| 047565.jpg | NGÔN TÔNG, hoặc MẬT TÔNG | NGÔN TÔNG, hOặc MẬT TÔNG | Hoa ×1 |
| 000718.jpg | yêu ngoài môi, thì ích gì ? Lại đừng nên vội làm bạo động, | yêu ngoài môi, thì ích gì? Lại đừng nên vội làm bạo động, | Thiếu ×1 |
| 000550.jpg | chỉ).– Mùng bốn (1 lượng, 5 chỉ.)– Mùng năm (1 lượng, | chỉ). – Mùng bốn (1 lượng, 5 chỉ.)– Mùng năm (1 lượng, | Thừa ×1 |
| 000557.jpg | chết tại Hà-ninh. ông Trần-thức-Nhận chết tại Thuận an. Còn | chết tại Hà-ninh, ông Trần-thức-Nhận chết tại Thuận an. Còn | Ký hiệu ×1 |
| 000527.jpg | đêm phải độ lữa.) Đức Tử-Dương chơn-nhơn | đêm phải đó lữa.) Đức Tử-Dương chơn-nhơn | Khác ×1 |
| 000040.jpg | m-đình-Long. | đình-Lo ng. | Thiếu ×2, Thừa ×1 |
| 000048.jpg | Muốn cho trưởng thọ chở vào thị phi. | Muốn cho trường thọ chớ vào thị phi. | Thanh ×2 |
| 000267.jpg | đỉnh; chất vàng chứa ngọc, nhà đủ kho-tang, | đỉnh ; chất vàng chứa ngọc, nhà đủ kho-tang. | Thừa ×1, Ký hiệu ×1 |

</details>

<details><summary>VietOCR gốc · số lỗi theo độ dài nhãn và 10 ví dụ test</summary>

| Ký tự nhãn | Số dòng | Thanh | Mũ/râu/đ | Hoa | Thiếu | Thừa | Ký hiệu | Khác |
|---|---|---|---|---|---|---|---|---|
| ≤20 | 551 | 42 | 12 | 53 | 350 | 43 | 59 | 46 |
| 21–40 | 659 | 120 | 56 | 210 | 321 | 152 | 100 | 76 |
| 41–60 | 1686 | 569 | 88 | 813 | 356 | 461 | 359 | 191 |
| >60 | 622 | 181 | 93 | 58 | 90 | 592 | 215 | 56 |

| Ảnh | Nhãn | Dự đoán | Phép sửa |
|---|---|---|---|
| 000048.jpg | Muốn cho trưởng thọ chở vào thị phi. | Muốn cho trường thọ chở vào thị phi. | Thanh ×1 |
| 002200.jpg | Trịnh vào Thuận Hóa, Thăng đến cửa quân Hoàng Ngũ Phúc xin | Trịnh vào Thuận Hóa, Thăng đến của quân Hoàng Ngũ Phúc xin | Mũ/râu/đ ×1 |
| 000601.jpg | Ở đời chở tinh thấp cao, | ở đời chở tinh thấp cao, | Hoa ×1 |
| 000227.jpg | Lợi danh được chút hão-huyền mà thôi. | Lợi danh được chút hão-huyền mà thôi | Thiếu ×1 |
| 002530.jpg | thuận,khi mới vào cung bà được liệt vào hàng Cơ, càng ngày càng | thuận, khi mới vào cung bà được liệt vào hàng Cơ, càng ngày càng | Thừa ×1 |
| 000267.jpg | đỉnh; chất vàng chứa ngọc, nhà đủ kho-tang, | đỉnh; chất vàng chứa ngọc, nhà đủ kho-tang. | Ký hiệu ×1 |
| 000412.jpg | Anh em hậu bạn ít được nhờ, một mình dựng nên gia- | Anh em bậu bạn ít được nhờ, một mình dựng nên gia- | Khác ×1 |
| 000018.jpg | Nhổ phung sao giá biết bao lổi lầm. | Nhồ phung sao giá biết bao lồi lầm | Thanh ×2, Thiếu ×1 |
| 000040.jpg | m-đình-Long. | - đình-Long. | Ký hiệu ×2 |
| 000115.jpg | cái vong đó, thì tự nhiên phải để riêng cái vong đó ra mà | xã cải vong đó, thì tự nhiên phải dề riêng cải vong đó ra mà nhau | Thanh ×3, Mũ/râu/đ ×1, Thừa ×8 |

</details>

<details><summary>VietOCR FT · số lỗi theo độ dài nhãn và 10 ví dụ test</summary>

| Ký tự nhãn | Số dòng | Thanh | Mũ/râu/đ | Hoa | Thiếu | Thừa | Ký hiệu | Khác |
|---|---|---|---|---|---|---|---|---|
| ≤20 | 551 | 6 | 5 | 1 | 9 | 18 | 9 | 2 |
| 21–40 | 659 | 26 | 6 | 1 | 10 | 19 | 15 | 14 |
| 41–60 | 1686 | 95 | 23 | 2 | 16 | 37 | 50 | 38 |
| >60 | 622 | 34 | 16 | 0 | 2 | 15 | 19 | 13 |

| Ảnh | Nhãn | Dự đoán | Phép sửa |
|---|---|---|---|
| 000460.jpg | mình đủ làm thầy người, mà xem người như | mình đũ làm thầy người, mà xem người như | Thanh ×1 |
| 000214.jpg | Số này là số đậu khoa cao, làm quan lớn, giàu-sang | Số nầy là số đậu khoa cao, làm quan lớn, giàu-sang | Mũ/râu/đ ×1 |
| 028678.jpg | Sao anh ngây thơ thế? Ừ, đúng là ngôi lầu | Sao anh ngây thơ thế? ừ, đúng là ngôi lầu | Hoa ×1 |
| 001044.jpg | Đức Thái-Thượng đặt kinh Cảm Ứng mà&#124; | Đức Thái-Thượng đặt kinh Cảm Ứng mà | Thiếu ×1 |
| 002530.jpg | thuận,khi mới vào cung bà được liệt vào hàng Cơ, càng ngày càng | thuận, khi mới vào cung bà được liệt vào hàng Cơ, càng ngày càng | Thừa ×1 |
| 000218.jpg | Mạng-môn xương cao. - Cổ lộ đốt xương.– Xương | Mạng-môn xương cao. – Cổ lộ đốt xương.– Xương | Ký hiệu ×1 |
| 000412.jpg | Anh em hậu bạn ít được nhờ, một mình dựng nên gia- | Anh em bậu bạn ít được nhờ, một mình dựng nên gia- | Khác ×1 |
| 000040.jpg | m-đình-Long. | « đình-Long. | Ký hiệu ×2 |
| 000048.jpg | Muốn cho trưởng thọ chở vào thị phi. | Muốn cho trường thọ chớ vào thị phi. | Thanh ×2 |
| 000115.jpg | cái vong đó, thì tự nhiên phải để riêng cái vong đó ra mà | cái vong đó, thì tự nhiên phải dễ riêng cái vong đó ra mà | Thanh ×1, Mũ/râu/đ ×1 |

</details>

<details><summary>DeepSeek-OCR · số lỗi theo độ dài nhãn và 10 ví dụ test</summary>

| Ký tự nhãn | Số dòng | Thanh | Mũ/râu/đ | Hoa | Thiếu | Thừa | Ký hiệu | Khác |
|---|---|---|---|---|---|---|---|---|
| ≤20 | 551 | 221 | 71 | 4 | 18 | 4517 | 104 | 201 |
| 21–40 | 659 | 398 | 239 | 19 | 58 | 454 | 58 | 243 |
| 41–60 | 1686 | 1094 | 343 | 26 | 185 | 517 | 149 | 440 |
| >60 | 622 | 411 | 204 | 24 | 25 | 167 | 26 | 157 |

| Ảnh | Nhãn | Dự đoán | Phép sửa |
|---|---|---|---|
| 041316.jpg | &quot;vạn&quot; | &lt;table&gt;&lt;tr&gt;&lt;td&gt;Category&lt;/td&gt;&lt;td&gt;Value&lt;/td&gt;&lt;/tr&gt;&lt;tr&gt;&lt;td&gt;1&lt;/td&gt;&lt;td&gt;100&lt;/td&gt;&lt;/tr&gt;&lt;tr&gt;&lt;td&gt;2&lt;/td&gt;&lt;td&gt;100&lt;/td&gt;&lt;/tr&gt;&lt;tr&gt;&lt;td&gt;3&lt;/ … [trích, tổng 4076 ký tự] | Thừa ×4071, Ký hiệu ×3, Khác ×2 |
| 002857.jpg | về). | \[ y = 1 \] | Thừa ×7, Ký hiệu ×3, Khác ×1 |
| 000505.jpg | qua; Mục tương lai nghĩa là nói việc nước sẻ đến. Cái | qua; Mục tương lai nghĩa là nói việc nước sẽ đến. Cái | Thanh ×1 |
| 000583.jpg | ngoại bang đối với nước ta, thợ dân ta như tôi mọi, nào | ngoại bang đối với nước ta, thọ dân ta như tôi mọi, nào | Mũ/râu/đ ×1 |
| 003436.jpg | thường lấy nước mang về. | Thường lấy nước mang về. | Hoa ×1 |
| 000718.jpg | yêu ngoài môi, thì ích gì ? Lại đừng nên vội làm bạo động, | yêu ngoài môi, thì ích gì? Lại đừng nên vội làm bạo động, | Thiếu ×1 |
| 003491.jpg | (Người Langsa nói: Chaque fois que la pure Doctrine | (Người Langsa nói : Chaque fois que la pure Doctrine | Thừa ×1 |
| 000267.jpg | đỉnh; chất vàng chứa ngọc, nhà đủ kho-tang, | đỉnh; chất vàng chứa ngọc, nhà đủ kho-tang. | Ký hiệu ×1 |
| 000433.jpg | hiệu riêng. | hieu riêng. | Khác ×1 |
| 000018.jpg | Nhổ phung sao giá biết bao lổi lầm. | Nhỏ phụng sao giá biết bao lôi lắm. | Thanh ×2, Mũ/râu/đ ×1, Khác ×1 |

</details>

<details><summary>PaddleOCR FT + luật T-18 · số lỗi theo độ dài nhãn và 10 ví dụ test</summary>

| Ký tự nhãn | Số dòng | Thanh | Mũ/râu/đ | Hoa | Thiếu | Thừa | Ký hiệu | Khác |
|---|---|---|---|---|---|---|---|---|
| ≤20 | 551 | 8 | 2 | 1 | 10 | 9 | 15 | 0 |
| 21–40 | 659 | 26 | 9 | 2 | 4 | 11 | 13 | 15 |
| 41–60 | 1686 | 77 | 17 | 0 | 17 | 18 | 25 | 33 |
| >60 | 622 | 27 | 17 | 0 | 10 | 6 | 0 | 5 |

| Ảnh | Nhãn | Dự đoán | Phép sửa |
|---|---|---|---|
| 000460.jpg | mình đủ làm thầy người, mà xem người như | mình đũ làm thầy người, mà xem người như | Thanh ×1 |
| 000115.jpg | cái vong đó, thì tự nhiên phải để riêng cái vong đó ra mà | cái vong đó, thì tự nhiên phải dể riêng cái vong đó ra mà | Mũ/râu/đ ×1 |
| 047565.jpg | NGÔN TÔNG, hoặc MẬT TÔNG | NGÔN TÔNG, hOặc MẬT TÔNG | Hoa ×1 |
| 000718.jpg | yêu ngoài môi, thì ích gì ? Lại đừng nên vội làm bạo động, | yêu ngoài môi, thì ích gì? Lại đừng nên vội làm bạo động, | Thiếu ×1 |
| 000550.jpg | chỉ).– Mùng bốn (1 lượng, 5 chỉ.)– Mùng năm (1 lượng, | chỉ). – Mùng bốn (1 lượng, 5 chỉ.)– Mùng năm (1 lượng, | Thừa ×1 |
| 000557.jpg | chết tại Hà-ninh. ông Trần-thức-Nhận chết tại Thuận an. Còn | chết tại Hà-ninh, ông Trần-thức-Nhận chết tại Thuận an. Còn | Ký hiệu ×1 |
| 000527.jpg | đêm phải độ lữa.) Đức Tử-Dương chơn-nhơn | đêm phải đó lữa.) Đức Tử-Dương chơn-nhơn | Khác ×1 |
| 000040.jpg | m-đình-Long. | đình-Lo ng. | Thiếu ×2, Thừa ×1 |
| 000048.jpg | Muốn cho trưởng thọ chở vào thị phi. | Muốn cho trường thọ chớ vào thị phi. | Thanh ×2 |
| 000267.jpg | đỉnh; chất vàng chứa ngọc, nhà đủ kho-tang, | đỉnh ; chất vàng chứa ngọc, nhà đủ kho-tang. | Thừa ×1, Ký hiệu ×1 |

</details>

<details><summary>PaddleOCR gốc + luật T-10 · số lỗi theo độ dài nhãn và 10 ví dụ test</summary>

| Ký tự nhãn | Số dòng | Thanh | Mũ/râu/đ | Hoa | Thiếu | Thừa | Ký hiệu | Khác |
|---|---|---|---|---|---|---|---|---|
| ≤20 | 551 | 226 | 245 | 9 | 272 | 26 | 56 | 141 |
| 21–40 | 659 | 490 | 489 | 11 | 1156 | 60 | 52 | 383 |
| 41–60 | 1686 | 1640 | 1633 | 12 | 5289 | 133 | 189 | 1381 |
| >60 | 622 | 744 | 1013 | 1 | 2544 | 29 | 77 | 705 |

| Ảnh | Nhãn | Dự đoán | Phép sửa |
|---|---|---|---|
| 000151.jpg | dược. Nói vậy không nhằm. Bằng chẳng nói | duc. Nói váy khòng nhằm. Bằng chăng nói | Thanh ×1, Thiếu ×1, Khác ×3 |
| 000218.jpg | Mạng-môn xương cao. - Cổ lộ đốt xương.– Xương | Mang-môn xuống cao. — Có lò dót xưrong.— Xuống | Thanh ×1, Mũ/râu/đ ×5, Thừa ×1, Ký hiệu ×2, Khác ×4 |
| 005328.jpg | - Mão Cầu, III, 351 | - Mão Câu, III, 351 | Thanh ×1 |
| 000144.jpg | Thóa lưu tinh | Thóa luu tinh | Mũ/râu/đ ×1 |
| 020736.jpg | TÀU LÊN RÕ RÀNG, KHÔNG | TÀU LÊn RÕ RÀNG, KHÔNG | Hoa ×1 |
| 000433.jpg | hiệu riêng. | hiu riêng. | Thiếu ×1 |
| 018196.jpg | Phước Chính. | Phước Chính.  | Thừa ×1 |
| 001167.jpg | S.C.T, 25 | S.C.T.2-5 | Ký hiệu ×3 |
| 003389.jpg | Nhắc lại thánh hoàng, | Nhạc lại thánh hoàng, | Khác ×1 |
| 000018.jpg | Nhổ phung sao giá biết bao lổi lầm. | Nho phung sao giá biet bao lôi lâm. | Thanh ×2, Khác ×2 |

</details>
