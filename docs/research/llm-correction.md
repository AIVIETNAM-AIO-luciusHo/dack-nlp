# Chọn cách chạy DeepSeek cho sửa lỗi OCR tiếng Việt · Issue #36

**Khuyến nghị dùng DeepSeek API chính thức (`deepseek-chat`) cho bước sửa lỗi LLM - cần Lực duyệt trước khi cấp khóa/nạp phí (chưa tự trả tiền).** Thử nghiệm cục bộ với hai mô hình lượng tử/chưng cất (`DeepSeek-R1-Distill-Qwen-1.5B` FP16 và `7B` 4-bit NF4) trên 10 câu tiếng Việt sai dấu trích từ tập validation cho thấy **0/10 câu đạt yêu cầu**: mô hình liên tục sinh chuỗi suy luận dài hoặc bịa từ/chuyển sang tiếng Anh, khiến CER tăng từ `15.51%` lên trên `1300%`, trong khi tốc độ chỉ đạt `17.5–26.5 giây/câu` và bản 7B vượt ngưỡng giữ chỗ `6.144 MiB` của RTX 3050 6 GB.

## 1. So sánh các cách chạy DeepSeek

| Cách chạy | Mô hình tiêu biểu | Vừa GPU 6 GB (6.144 MiB)? | Tốc độ ước tính / thực đo | Chi phí | Cần tài khoản / khóa API? |
|---|---|---|---|---|---|
| **(a) Cục bộ qua Ollama (GGUF Q4_K_M)** | `deepseek-r1:1.5b` (~1.1 GB)<br>`deepseek-r1:7b` (~4.7 GB) | **1.5B:** Có (~1.5–2 GB VRAM).<br>**7B:** Sát ngưỡng (~5.2–5.8 GB VRAM ở context ngắn), dễ tràn VRAM khi chạy cùng tiến trình OCR hoặc tác vụ đồ họa hệ điều hành. | Nhanh hơn HF 4-bit về token/giây nhờ `llama.cpp`, nhưng tổng thời gian/câu vẫn chậm (ước tính vài giây đến ~15–20 s/câu) vì dòng R1 sinh chuỗi `<think>...</think>` dài. | 0 VNĐ (chỉ tốn điện/phần cứng cục bộ). | Không. |
| **(b) Cục bộ qua HuggingFace Transformers** | `DeepSeek-R1-Distill-Qwen-1.5B` (FP16)<br>`DeepSeek-R1-Distill-Qwen-7B` (4-bit NF4) | **1.5B FP16:** Có (đo thực tế trên T4: `3.427,8 MiB` cấp phát / `3.462,0 MiB` giữ chỗ).<br>**7B 4-bit:** Không an toàn (đo thực tế: `5.464,5 MiB` cấp phát / `6.880,0 MiB` giữ chỗ - vượt RTX 3050 khoảng `736 MiB`).<br>**7B FP16:** Không (~14 GB). | Rất chậm: đo thực tế trên Tesla T4 đạt **17.53 s/câu** (1.5B FP16) và **26.52 s/câu** (7B 4-bit), chưa tính 31–117 s nạp mô hình. | 0 VNĐ (máy chung hoặc Kaggle/Colab T4). | Không (mô hình công khai; tùy chọn `HF_TOKEN` để tải nhanh hơn). |
| **(c) DeepSeek API chính thức** | `deepseek-chat` (DeepSeek-V3, không sinh `<think>`)<br>`deepseek-reasoner` (DeepSeek-R1) | **Không cần GPU** (0 MiB VRAM cục bộ; không tranh chấp RTX 3050 với bước OCR). | Nhanh với `deepseek-chat` (~0.5–2 s/yêu cầu cho câu ngắn; có thể gom theo lô nhiều dòng để giảm độ trễ và tổng số request). Phụ thuộc mạng và rate limit. | Trả phí theo token (rất thấp với dòng văn bản ngắn - chạy vài nghìn dòng val/test thường dưới 1–2 USD nếu gom lô), **không có gói miễn phí vĩnh viễn**. | **Có** (tài khoản `platform.deepseek.com`, nạp credit và đọc khóa qua biến môi trường `DEEPSEEK_API_KEY`, tuyệt đối không commit). |

**Nhận xét cốt lõi giữa cục bộ và API:** Các bản DeepSeek chạy được trên GPU 6 GB đều là dòng **DeepSeek-R1-Distill** (mô hình suy luận chưng cất cỡ nhỏ, thiên về toán/lập trình tiếng Anh-Trung), không có bản DeepSeek-V3 nhẹ chạy cục bộ. Ngược lại, `deepseek-chat` qua API là mô hình đầy đủ không sinh thẻ suy luận, hiểu tiếng Việt tốt hơn nhiều và không bị giới hạn 6 GB VRAM.

## 2. Thử nghiệm thực tế trên 10 câu tiếng Việt sai dấu

### Thiết lập thử nghiệm

* **Phần cứng:** Kaggle Tesla T4 (15.360 MiB VRAM, chạy trên GPU 0), thư viện `transformers` + `bitsandbytes` (NF4 double-quant, compute `float16`).
* **Mẫu dữ liệu:** 10 câu trích từ `labels.txt` thuộc `splits/val.txt` (không dùng `splits/test.txt`), tổng 503 ký tự sau chuẩn hóa NFC. Câu sai dấu được tạo thủ công bằng cách bỏ dấu, đổi thanh điệu, nhầm `d/đ` và giữ nguyên cấu trúc sách cũ (từ cổ như `đặng`, địa danh, chữ số, dấu câu, chú thích `(2)`). CER đầu vào trước khi sửa là **15.51%** (`78/503`).
* **Prompt sử dụng:**
  * System: *"Bạn là công cụ sửa lỗi dấu và chính tả tiếng Việt cho đầu ra OCR sách cũ. Giữ nguyên từ cổ, tên riêng, số và dấu câu. CHỈ trả về đúng dòng văn bản đã sửa, KHÔNG giải thích, KHÔNG thêm hoặc bớt từ."*
  * User: *"Sửa lỗi dấu câu sau:\n\<câu sai dấu\>"*
* **Cấu hình sinh:** `max_new_tokens=512`, `do_sample=False` (greedy decoding để giữ tính xác định khi tái lập); phần trong cặp thẻ `<think>...</think>` được lọc bỏ nếu mô hình đóng thẻ hợp lệ.

### Tổng hợp số đo hai cấu hình cục bộ (HuggingFace Transformers trên T4)

| Mô hình (chế độ) | Nạp mô hình | VRAM đỉnh PyTorch | Giây/câu (TB) | CER đầu vào → sau LLM | Câu đạt yêu cầu |
|---|---:|---|---:|---:|---:|
| `DeepSeek-R1-Distill-Qwen-1.5B` (FP16) | 31.26 s | 3427.8 MiB cấp phát, 3462.0 MiB giữ chỗ | 17.53 s | 15.51% → **1321.87%** | 0/10 |
| `DeepSeek-R1-Distill-Qwen-7B` (4-bit NF4) | 117.15 s | 5464.5 MiB cấp phát, 6880.0 MiB giữ chỗ | 26.52 s | 15.51% → **1460.83%** | 0/10 |

### Kết quả chi tiết 10 câu - `DeepSeek-R1-Distill-Qwen-7B` (4-bit NF4)

| # | Ảnh (`val.txt`) | Câu gốc | Câu sai dấu | Câu LLM trả | Bịa / thêm / bớt từ? | Thời gian (s) |
|---:|---|---|---|---|---|---:|
| 1 | `000025.jpg` | khiến người gạt lụy mà cười, vả đặng tài lợi tự nhiên, | khien nguoi gat lụy mà cuơi, vả dang tai lợi tu nhiên, | *(Chạm trần 512 tok không đóng `</think>`, giải thích bằng tiếng Anh: `"Okay, so I need to help fix the grammar... 'kinh nguoi gat lụy mà tràn cuơi, vả chính tai lumin tu nhiên,'"`) * | **Có (nặng)** - 12 → 343 từ; bịa `tràn`, `lumin`, tự đổi `khiến→kinh`. | 32.95 |
| 2 | `002119.jpg` | là cốt để tránh mũi tên thứ nhì rất có thể tiếp | là cọt để tranh mùi tên thứ nhi rát có thể tiep | *(Chạm trần 512 tok không đóng `</think>`, suy luận tiếng Anh: `"Okay, so I need to... 'là cơ để tranh holography tên thứ ni rát có thể tiếp.'"`) * | **Có (nặng)** - 12 → 316 từ; bịa từ tiếng Anh `holography`. | 32.68 |
| 3 | `006851.jpg` | một ngọn núi nhỏ, đứng xa trông như hình người | mot ngon nui nho, dung xa trong nhu hinh nguoi | Một ngon nhobao, dung xà trong cảnh người. | **Có** - 10 → 8 từ; bớt từ và bịa `nhobao`, đổi nghĩa `cảnh người`. | 16.77 |
| 4 | `007074.jpg` | bệnh nặng, miễn cưỡng cầm bút viết câu đối rằng: | bệnh nang, miên cuong cam but viết câu đôi ràng: | *(Chạm trần 512 tok không đóng `</think>`, suy luận tiếng Anh: `"...'bệnh nang, miên cuong cam dare viết câu pairwise'"`) * | **Có (nặng)** - 10 → 359 từ; bịa `dare`, `pairwise`. | 32.63 |
| 5 | `015319.jpg` | Muối: sản ở hai huyện Bình Chính và Phong Lộc. | Muôi: san ở hai huyên Bình Chinh và Phong Lọc. | Muôi: hisi ở hai huyên Bình Chinh và Phong Lọc. | **Có** - bịa từ `hisi` thay cho `san`, không sửa được dấu nào. | 27.89 |
| 6 | `026627.jpg` | Chữ tài chữ mệnh khéo là ghét nhau(2) | Chư tài chu mệnh kheo là ghet nhau(2) | Chư tài chu mẫu kheo là nhau(2) | **Có** - 8 → 7 từ; làm mất từ `ghét`, đổi `mệnh→mẫu`, không sửa dấu. | 23.75 |
| 7 | `033899.jpg` | hoa Ba Đình. Đồng bào nào có nhiệt tâm, muốn | hoa Ba Dinh. Đồng bao nào có nhiet tâm, muôn | Hoa Ba Dinh. Điều bao nào có Nhit thầm, muôn. | **Có** - đổi `Đồng→Điều`, bịa `Nhit thầm`, tự thêm dấu `.`. | 19.59 |
| 8 | `041355.jpg` | Xứ Quảng Nam có 2 phủ là Điện Bàn, Thăng Hoa. Phủ Điện Bàn có | Xư Quảng Nam co 2 phu là Điên Bàn, Thăng Hoa. Phủ Dien Ban có | Xư Quảng Nam có 2 phu làĐiên Bàn, Thăng Hoa. Dien Ban có. | **Có** - 15 → 13 từ; bỏ từ `Phủ`, dính chữ `làĐiên`, thêm dấu `.`. | 21.60 |
| 9 | `053308.jpg` | - Bên kia đông bên ta ít, không đánh thì không thoát được. | - Bên kia đong bên ta it, không danh thì khong thoạt dược. | *(Chạm trần 512 tok không đóng `</think>`, suy luận tiếng Anh: `"...'Bene kia đong bên ta, không danh thì khong throät dược.'"`) * | **Có (nặng)** - 13 → 336 từ; mất gạch đầu dòng `-`, bịa `Bene`, `throät`. | 32.64 |
| 10 | `067315.jpg` | mà chỉ phản đối chính sách ngược đãi người Việt Nam. Theo ông, | ma chi phan doi chinh sach nguoc dai nguoi Viet Nam. Theo ong, | Mã chi phân đổi chính sách về science and technology of Vietnam. According to the government. | **Có (nặng)** - 13 → 16 từ; bịa và dịch sang tiếng Anh nửa cuối câu. | 24.69 |

### Kết quả tóm tắt 10 câu - `DeepSeek-R1-Distill-Qwen-1.5B` (FP16)

| # | Ảnh (`val.txt`) | Kết quả LLM trả (tóm lược) | Bịa / thêm / bớt từ? | Thời gian (s) |
|---:|---|---|---|---:|
| 1 | `000025.jpg` | Giải thích tiếng Việt rồi lặp vô hạn cụm `"tannhau,"` đến 512 tok | **Có (nặng)** - 12 → 383 từ | 21.36 |
| 2 | `002119.jpg` | Trả lời kiểu chatbot: `"Tôi có thể giúp bạn sửa lỗi dấu câu sau. Vui lòng cho mình..."` | **Có (nặng)** - 12 → 35 từ, không trả câu đã sửa | 9.02 |
| 3 | `006851.jpg` | Bịa tên công cụ `"X bamboo"` và viết hướng dẫn 3 giai đoạn đến 512 tok | **Có (nặng)** - 10 → 152 từ | 20.09 |
| 4 | `007074.jpg` | Giải thích nghĩa sai của `"bệnh nang"` bằng tiếng Anh (`"to speak"`) | **Có (nặng)** - 10 → 82 từ | 8.66 |
| 5 | `015319.jpg` | Khuyên dùng `"Apache POI, Apache Tika"` và lặp vô hạn đến 512 tok | **Có (nặng)** - 10 → 138 từ | 19.79 |
| 6 | `026627.jpg` | Bịa công cụ `"Xuan"`, trộn chữ Hán (`却不`), chép lại nguyên câu sai | **Có (nặng)** - 8 → 106 từ | 16.75 |
| 7 | `033899.jpg` | Khuyên dùng `"OCR Studio hoặc Wordle"` và lặp vô hạn đến 512 tok | **Có (nặng)** - 10 → 229 từ | 19.88 |
| 8 | `041355.jpg` | Bịa công cụ `"Xuan quang"` và liệt kê các bước cài OCR | **Có (nặng)** - 15 → 104 từ | 19.85 |
| 9 | `053308.jpg` | Bịa công cụ `"besian"`, bịa ký tự lạ (`zbacz`, `rank thay dzo`) đến 512 tok | **Có (nặng)** - 13 → 180 từ | 19.99 |
| 10 | `067315.jpg` | Bịa mục từ `"Biên"` và dịch sai sang tiếng Anh (`"The food is bad in Vietnam."`) | **Có (nặng)** - 13 → 137 từ | 19.89 |

**Nguyên nhân thất bại của các bản DeepSeek cục bộ:**
1. **Năng lực tiếng Việt hạn chế ở bản chưng cất cỡ nhỏ:** Ngay cả 6 câu mà `7B (4-bit)` đóng đúng thẻ `</think>` và trả về 1 dòng ngắn, mô hình vẫn không khôi phục được dấu tiếng Việt cơ bản mà sinh từ rác (`nhobao`, `hisi`, `Nhit thầm`) hoặc trượt sang tiếng Anh.
2. **Chi phí chuỗi suy luận `<think>` và lỗi lặp:** Dòng `DeepSeek-R1-Distill` vốn được huấn luyện để suy luận từng bước (CoT), rất nhạy với `do_sample=False` và `system` prompt, dễ kéo dài hàng trăm token cho mỗi dòng văn bản ngắn 10–15 từ.
3. **Nút thắt tốc độ và VRAM 6 GB:** Với tốc độ `17.5–26.5 s/câu`, chạy toàn bộ tập val/test vài nghìn dòng sẽ tốn hàng chục giờ; ngoài ra bản 7B 4-bit đã giữ chỗ tới `6.880 MiB`, vượt RTX 3050 `6.144 MiB`.

## 3. Khuyến nghị cho Spec 004

* **Khuyến nghị chính: Dùng DeepSeek API chính thức (`deepseek-chat`).**
  * **Lý do:** Phần sửa lỗi chiếm **35% điểm** trong bảng kết quả cuối kỳ. Kết quả thực nghiệm cho thấy các bản DeepSeek chạy cục bộ (1.5B và 7B distill) không thể làm giảm CER mà còn phá hỏng đầu ra OCR nghiêm trọng và quá chậm. Sử dụng `deepseek-chat` (mô hình đầy đủ, không sinh `<think>`) giải quyết đồng thời cả 3 vấn đề: chất lượng tiếng Việt cao, tốc độ nhanh và 0 MiB VRAM cục bộ.
  * **Yêu cầu quyết định từ Lực:** Do API chính thức cần tài khoản và nạp phí (ước tính rất nhỏ cho vài nghìn dòng val/test khi gom lô), **đề xuất Lực duyệt ngân sách/cấp khóa API trước khi triển khai Spec 004** (thành viên không tự chi trả). Khi cài đặt mã nguồn, khóa API chỉ được nạp qua biến môi trường (`DEEPSEEK_API_KEY` trong file `.env` đã nằm trong `.gitignore`), **tuyệt đối không commit vào repo**.
  * **Biện pháp chống bịa từ khi viết `correct()`:** Ép đầu ra ngắn gọn bằng prompt chặt, kiểm tra hậu xử lý (nếu tỷ lệ chênh lệch số từ hoặc độ dài ký tự so với đầu vào vượt ngưỡng, hoặc xuất hiện ký tự ngoài bảng chữ cái tiếng Việt/Latinh thì giữ nguyên câu đầu vào của OCR).
* **Phương án dự phòng (nếu Lực chốt không dùng API trả phí):** Giảng viên/trợ giảng đã xác nhận mô hình so sánh có thể linh hoạt thay đổi. Trong trường hợp bắt buộc chạy 0 đồng cục bộ hoặc trên Kaggle T4, không nên tiếp tục với `DeepSeek-R1-Distill` mà nên chuyển sang thử một LLM đa ngôn ngữ dạng Instruct không suy luận (như `Qwen2.5-3B/7B-Instruct` qua Ollama/HF) để tránh chuỗi `<think>` và cải thiện độ bám sát tiếng Việt.

## 4. Tái lập thử nghiệm

Thử nghiệm được chạy trên Kaggle Notebook (GPU Tesla T4 x2, chỉ dùng `cuda:0`, Internet bật, cài thêm `bitsandbytes`). Để tái lập:

1. Trích 10 câu thử nghiệm từ bộ dữ liệu lớp (`archive/data/data/labels.txt`) theo các đường dẫn trong bảng mục 2 (tất cả đều nằm trong `splits/val.txt`) và tạo chuỗi sai dấu tương ứng.
2. Nạp lần lượt `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (`torch.float16`) và `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)`).
3. Chạy sinh tuần tự từng câu với `max_new_tokens=512`, `do_sample=False`, đo thời gian có `torch.cuda.synchronize(0)`, đo bộ nhớ đỉnh bằng `torch.cuda.max_memory_allocated(0)` / `max_memory_reserved(0)`, và tính CER bằng khoảng cách Levenshtein sau chuẩn hóa Unicode NFC (khớp `src.eval.metrics.cer`).

## 5. Kết quả thực nghiệm DeepSeek API trên `paddleocr_ft` (T-19)

### 1. Thiết lập khóa API và cấu hình chạy

Khóa API được nạp qua biến môi trường ngay trong phiên terminal chạy lệnh (không lưu vào mã nguồn, file cấu hình hay commit):

```bash
read -s DEEPSEEK_API_KEY && export DEEPSEEK_API_KEY

```

* **Đầu vào OCR tốt nhất:** `paddleocr_ft` (`results/paddleocr_ft-val-20261219-145255` và `results/paddleocr_ft-test-20261219-234630`).
* **Mô hình API:** `deepseek-flash` (endpoint `https://api.deepseek.com/chat/completions`, tắt chế độ suy luận bằng `"thinking": {"type": "disabled"}`, `temperature=0.0`).
* **Bộ lọc gửi API:** `--only-suspect` (chỉ gửi các dòng chứa ít nhất 1 âm tiết có tần suất `< 2` trong `vi_syllables.txt`; các dòng còn lại giữ nguyên đầu ra OCR; CER/WER/Exact vẫn tính trên đủ 3.518 dòng).
* **Ngưỡng lớp bảo vệ (`DEFAULT_GUARD`):** `max_word_diff=0`, `max_len_ratio_diff=0.15`, `max_cer_diff=0.35`, chặn thẻ `<think>`, đầu ra nhiều dòng hoặc chứa câu giải thích.
* **Prompt nguyên văn (chốt sau `tune300` trên 300 dòng `val` cố định, `seed=42`):**
> Bạn là công cụ sửa lỗi dấu và chính tả tiếng Việt cho đầu ra OCR sách cổ/cận đại. Chỉ sửa lỗi dấu và lỗi nhận dạng ký tự hiển nhiên; giữ nguyên từ cổ, tên riêng, chữ số, dấu câu, hoa/thường và đúng số từ của câu gốc. Nếu câu đã đúng hoặc không chắc chắn, giữ nguyên nguyên văn. CHỈ trả về đúng một dòng văn bản kết quả, KHÔNG giải thích, KHÔNG thêm bớt từ.



### 2. Kết quả định lượng (`tune300`, `val` và `test`)

Đơn giá tham chiếu `deepseek-flash` giờ thấp điểm: `$0,15 / 1M` input token, `$0,60 / 1M` output token.

| Lượt chạy | Result Card | `n_sent` / `n` | CER trước → sau | WER trước → sau | Exact trước → sau | Câu đúng bị sửa sai | Bị chặn | Thời gian | Token (in / out) | Chi phí (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tune300` (`val`) | *(không lưu)* | 16 / 300 (5,33%) | `0,00216` → `0,00231` | `0,01035` → `0,01104` | `93,00%` → `92,67%` | 2 / 279 (0,72%) | 0 (0,00%) | 6,98s (0,44s/dòng gửi) | 3.055 / 304 | `$0,000641` |
| `val` đầy đủ | `paddleocr_ft+llm-val-20261222-230132` | 228 / 3.518 (6,48%) | `0,00214` → `0,00298` | `0,01030` → `0,01253` | `93,06%` → `91,61%` | 66 / 3.274 (2,02%) | 9 (3,95%) | 118,33s (0,52s/dòng gửi) | 43.698 / 4.502 | `$0,009256` |
| `test` (chạy 1 lần) | `paddleocr_ft+llm-test-20261222-230747` | 232 / 3.518 (6,59%) | `0,00246` → `0,00298` | `0,01201` → `0,01328` | `91,56%` → `90,42%` | 51 / 3.221 (1,58%) | 13 (5,60%) | 100,44s (0,43s/dòng gửi) | 44.700 / 4.792 | `$0,009580` |

### 3. Phân tích lỗi (từ Top 20 ví dụ tệ nhất trên `val` và `test`)

Trên đầu ra `paddleocr_ft` đã rất sạch (`val` CER `0,214%`, `test` CER `0,246%`), hậu xử lý bằng `deepseek-flash` làm CER tăng nhẹ (`+0,084%` trên `val`, `+0,052%` trên `test`). Quan sát các ví dụ tệ nhất cho thấy 3 nhóm nguyên nhân chính:

1. **Chuẩn hóa chính tả cổ / quy tắc đặt dấu cũ (phổ biến nhất):** Tập dữ liệu sách cũ giữ nguyên cách bỏ dấu và từ ngữ cổ (`nghiã`, `miả`, `qùy`, `phiá`, `Chuá`, `bưà`, `chẩy`, `Tu-đà-huờn`, `coọng nước`), trong khi LLM tự đưa về chính tả hiện đại (`nghĩa`, `mỉa`, `quỳ`, `phía`, `Chúa`, `bừa`, `chảy`, `Tu-đà-hoàn`, `cọng nước`).
2. **Nhãn gốc chứa lỗi in / lỗi ký tự hoặc ngoặc kép CSV:** Nhiều dòng tăng CER cao nhất có nhãn gốc bị sai chính tả hoặc dính `""` (`NGUYÈN STR PHIEN`, `NGURÒI BÈ TỘI PHAI LÀM HÉT CHÚC TRÁCH`, `GIURA CHG...`, `"chuộc nhân loại"", v.v..."`). `paddleocr_ft` đọc sát chữ trên ảnh/nhãn, còn LLM sửa lại thành tiếng Việt đúng nên bị tính phạt CER.
3. **Sửa lố trên tên riêng, từ phiên âm và từ ngắn:** Một số ca LLM sửa sai ngữ nghĩa thật như `Chu Tzu` → `Chu Tử`, `Kí Sơn` → `Kì Sơn`, `Thị Phân` → `Thị Phần`, `Ban đêm` → `Bạn đêm`, `Nhớ nnh` (nhãn `Nhớ anh`) → `Nhớ nhỉ`. Lớp bảo vệ đã chặn thành công `9` ca trên `val` và `13` ca trên `test` (chủ yếu do lệch số từ `word_count`).

**Kết luận cho hệ thống:** Tương tự bộ sửa bằng luật (T-18), khi OCR fine-tune đã đạt CER quanh `0,2%–0,25%` trên sách cổ/cận đại, việc bật hậu xử lý LLM đại trà không giảm thêm CER do xung đột giữa chính tả hiện đại của LLM với chính tả cổ và lỗi in trong nhãn gốc.

