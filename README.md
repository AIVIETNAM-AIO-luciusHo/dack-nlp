# dack-nlp — Đọc sách tiếng Việt: từ ảnh ra văn bản đúng

Đồ án cuối kỳ: ảnh dòng chữ → OCR → sửa lỗi dấu, đo CER trên tập test tự chia.
Quy trình làm việc: [docs/WORKFLOW.md](docs/WORKFLOW.md). Đặc tả MVP: [specs/001-mvp-ocr-correction](specs/001-mvp-ocr-correction).


## Thành viên nhóm 
 Họ và tên | MSSV | Email sinh viên |
| --- | --- | --- | 
| **Hồ Văn Lực** | `24120374` | 24120374@student.hcmus.edu.vn | 
| **Vũ Minh Quang** | `24120128` | 24120128@student.hcmus.edu.vn |
| **Mạnh Trọng Kiên** | `22120167` | 22120167@student.hcmus.edu.vn | 
| **Phạm Đức Toàn** | `24120467` | 24120467@student.hcmus.edu.vn | 


---

## Dựng môi trường (Python 3.12)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest            # chạy test (CPU)
bash scripts/repo_guard.sh   # kiểm tra không có dữ liệu/trọng số trong git
```
Mỗi mô hình OCR có môi trường riêng `envs/<tên>/` (gói nặng xung đột nhau); lệnh dựng nằm đầu `envs/<tên>/requirements.txt`. Cần GPU NVIDIA, wheel CUDA 12.6.
```bash
# PaddleOCR (PP-OCRv6)
uv venv envs/paddle --python 3.12
uv pip install --python envs/paddle/bin/python -r envs/paddle/requirements.txt \
  --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/ --index-strategy unsafe-best-match
# VietOCR
uv venv envs/vietocr --python 3.12
uv pip install --python envs/vietocr/bin/python -r envs/vietocr/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
```

**VietOCR trên máy sạch:** config đã nằm trong repo (`src/ocr/vietocr_cfg/`), nhưng trọng số vẫn tải từ `vocr.vn` (chứng chỉ TLS hết hạn, không tắt kiểm tra). Hãy đặt sẵn file trọng số vgg_transformer tại `/tmp/vgg_transformer.pth` (sha256 `380512193a8b6cbf6fad80deacdc9b6939d10d473d199892fc6408d13775ea59`) để thư viện bỏ qua bước tải; copy từ máy đã có cache. Thư viện coi file đã có là dùng luôn, kể cả file tải dở, nên luôn kiểm tra sha256 trước.

**Windows, không có GPU (chạy CPU):** hướng dẫn đủ bước, kể cả thêm Paddle để tách dòng, ở [docs/setup-demo-windows.md](docs/setup-demo-windows.md). Tóm tắt phần VietOCR: dùng `envs\<tên>\Scripts\python.exe` thay cho `envs/<tên>/bin/python`, và wheel torch CPU. Thư mục `envs/vietocr/` đã có sẵn `requirements.txt` nên `uv venv` từ chối tạo; tạm dời file ra rồi đưa về (đừng dùng `--clear`, nó xoá luôn file này). Chạy trong Git Bash:
```bash
mv envs/vietocr/requirements.txt req.tmp && rmdir envs/vietocr && uv venv envs/vietocr --python 3.12 && mv req.tmp envs/vietocr/requirements.txt
uv pip install --python envs/vietocr/Scripts/python.exe -r envs/vietocr/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
# Trọng số: thư viện tự tải rất chậm (có thể treo hàng chục phút); tải trước bằng curl vào thư mục tạm của Windows
curl -L -C - -o "$TEMP/vgg_transformer.pth.part" https://vocr.vn/data/vietocr/vgg_transformer.pth \
  && sha256sum "$TEMP/vgg_transformer.pth.part"   # phải ra 380512…ea59, rồi mới đổi tên:
mv "$TEMP/vgg_transformer.pth.part" "$TEMP/vgg_transformer.pth"
```
Đã thử (12/2026): một dòng ~0,6 s, một trang 16 dòng ~9 s trên CPU. `paddlepaddle-gpu` không chạy được trên máy không có GPU NVIDIA.

## Fine-tune PaddleOCR (T-15, đạt)
Bản đạt do Kiên huấn luyện trên Colab T4: `src/ocr/paddleocr_ft.yml` (PP-OCRv6 small rec, 48×1536, batch 16, AMP O1, lr 2e-4, warmup 1 epoch, **12 epoch = 47.484 bước**, `num_workers` 2 qua `-o Train.loader.num_workers=2`). CER test 0,00246 (val 0,00214).
Tạo lại (từ gốc repo, môi trường `envs/paddle` và PaddleOCR v3.8.0 như `docs/research/paddleocr-finetune.md` §1; `ROOT=$PWD`):
```bash
python -m src.ocr.paddleocr_ft_lists --data my-docs/data/data --splits splits --out work/ft   # train_list/val500_list/vi_dict
# pretrained PP-OCRv6_small_rec (work/ft/PP-OCRv6_small_rec_pretrained.pdparams) -> init.pdparams (đầu CTC theo vi_dict)
cd work/PaddleOCR && export PYTHONPATH=.
python $ROOT/src/ocr/paddleocr_ft_init.py ../ft/PP-OCRv6_small_rec_pretrained.pdparams ../ft/vi_dict.txt ../ft/init.pdparams
python tools/train.py -c $ROOT/src/ocr/paddleocr_ft.yml -o Global.pretrained_model=../ft/init Train.loader.num_workers=2
```
`eval_batch_step` 3957 (≈1 epoch) đánh giá trên val500; chọn `best_accuracy` theo val500 (không dùng test), rồi xuất suy luận:
`python tools/export_model.py -c $ROOT/src/ocr/paddleocr_ft.yml -o Global.pretrained_model=../ft/out/best_accuracy Global.save_inference_dir=../ft/infer`.
Trọng số suy luận (`inference.pdiparams`) sha256 `bdfa4430f21c6a4f7e06fbea840fc2b087ce4c566d86a49f0b57ec7a9be7956f`, **không nằm trong git**; đặt ở `work/ft/infer` (hoặc `PADDLE_FT_DIR`). Đo: `PYTHONPATH=. envs/paddle/bin/python -m benchmark.run --model paddleocr_ft --split test`.
Các hướng thất bại cục bộ (latin v5 mobile, đoạn ngắn…) và runbook: [docs/research/paddleocr-finetune.md](docs/research/paddleocr-finetune.md).

## Fine-tune VietOCR (T-16)
VietOCR gốc cắt ảnh ở rộng 512 px (dòng của dữ liệu này rộng ~570 px ở cao 32) và thiếu `–“”—«»•ç`. Bản fine-tune dùng rộng tối đa 1024, vocab mở rộng, AMP, 32 000 bước, batch 16 (~2 giờ, RTX 3050 6 GB, ~71 ảnh/s). Trọng số **không nằm trong git**; tạo lại:
```bash
mkdir -p work/ft work/vt && python3 - <<'PY'   # danh sách (ảnh<TAB>nhãn), bỏ dòng có ký tự ngoài vocab mở rộng
import re
v = re.search(r"vocab: '(.*)'\n", open("src/ocr/vietocr_cfg/base.yml", encoding="utf-8").read()).group(1).replace("''", "'")
V = set(v + "–“”—«»•ç")
lab = dict(l.split("\t", 1) for l in open("my-docs/data/data/labels.txt", encoding="utf-8").read().splitlines())
for name, split, n in (("train_ext_list", "train", None), ("val500_ext_list", "val", 500)):
    ps = open(f"splits/{split}.txt").read().split()[:n]
    rows = [f"{p}\t{lab[p]}" for p in ps if all(c in V for c in lab[p])]
    open(f"work/ft/{name}.txt", "w", encoding="utf-8").write("\n".join(rows) + "\n")
PY
cd work/vt && PYTHONPATH=../.. ../../envs/vietocr/bin/python -m src.ocr.vietocr_train --iters 32000 --valid-every 4000 \
  --train-list $PWD/../ft/train_ext_list.txt --val-list $PWD/../ft/val500_ext_list.txt --out $PWD/out   # chạy ở work/vt: lmdb tạo tại chỗ
mkdir -p ../vietocr_ft && cp out/last.pth ../vietocr_ft/best.pth   # last.pth có CER val thấp hơn best.pth (xem dưới)
cd ../.. && PYTHONPATH=. envs/vietocr/bin/python -m benchmark.run --model vietocr_ft --split val
```
Kết quả val (3518 ảnh, chọn checkpoint theo val): `last.pth` CER **0,0030**, `best.pth` (theo acc val500) CER 0,0035, gốc 0,0365. sha256 trọng số dùng: `9098cf4b9f1f28dd3646686edc6614d5c1e9b5a3e64df7a2ecb3b096fa26dd42`. Test chỉ chạy một lần ở T-17.

## Cấu trúc
`src/{data,eval,ocr,correct}` mã nguồn · `src/page/` ảnh trang → ảnh dòng ([so sánh cách tách dòng](docs/research/page-lines.md)) · `web/` giao diện demo Streamlit ([cách chạy](web/README.md)) · `benchmark/` chạy đo · `tests/` · `splits/` danh sách chia dữ liệu · `results/` kết quả từng lần chạy.

Dữ liệu (`my-docs/`) và trọng số không đưa vào git.

## Tái lập kết quả
Dữ liệu giải nén ở `my-docs/data/data/` (không có trong git). Chạy từ thư mục gốc repo:
```bash
PYTHONPATH=. envs/paddle/bin/python  -m benchmark.run --model paddleocr_orig --split test
PYTHONPATH=. envs/vietocr/bin/python -m benchmark.run --model vietocr        --split test
python -m src.pipeline <ảnh dòng> --ocr vietocr     # OCR + sửa dấu (chạy bằng python của env mô hình)
```
Mỗi lần chạy ghi `results/<run-id>/{meta,metrics,predictions}`. Tham số chọn trên **val**, số báo cáo trên **test**. Chỉ một job GPU tại một thời điểm (RTX 3050 6 GB).

Kết quả trên **test** (3518 dòng; tham số chọn trên val, mỗi dòng đúng một run test; nguồn và kiểm tra rò rỉ/tái chạy: [results/TABLE_FINAL.md](results/TABLE_FINAL.md)):

| Hệ thống | CER | WER | Exact | Nguồn |
|---|---|---|---|---|
| PaddleOCR gốc | 0,13454 | 0,5335 | 0,0338 | `results/paddleocr_orig-test-20261206-215646` |
| PaddleOCR gốc + luật (đối chứng) | 0,12413 | 0,4792 | 0,0441 | cùng run + `correct({"min_count":2,"lam":1.5,"margin":14.0})` |
| VietOCR gốc | 0,03763 | 0,1247 | 0,3877 | `results/vietocr-test-20261207-221055` |
| VietOCR fine-tune (dự phòng) | 0,00327 | 0,0156 | 0,8971 | `results/vietocr_ft-test-20261209-225913` |
| DeepSeek-OCR | 0,06775 | 0,1318 | 0,3584 | `results/deepseek-ocr-test-20261210-233902` |
| **PaddleOCR fine-tune (OCR tốt nhất)** | **0,00246** | 0,0120 | 0,9156 | `results/paddleocr_ft-test-20261219-234630` |
| PaddleOCR fine-tune + luật (`PARAMS` no-op) | 0,00246 | 0,0120 | 0,9156 | cùng run + `correct(PARAMS)` |
| PaddleOCR fine-tune + LLM (DeepSeek, chỉ câu nghi ngờ) | 0,00298 | 0,0133 | 0,9042 | `results/paddleocr_ft+llm-test-20261222-230747` |

**Luật và LLM không giúp OCR đã fine-tune.** Luật chỉ giúp PaddleOCR gốc (CER 13,45% → 12,41%); trên OCR fine-tune mọi tham số đều làm xấu đi nên `PARAMS` là no-op. LLM làm CER tăng 0,00246 → 0,00298 (51/3221 câu đúng bị sửa sai). Phân tích lỗi: [docs/report/error-analysis.md](docs/report/error-analysis.md).

### Tái lập từng dòng (từ gốc repo; `--split test`, mỗi lệnh ghi một thư mục `results/<run-id>`)
```bash
# 1. PaddleOCR gốc / 2. PaddleOCR fine-tune (trọng số theo mục "Fine-tune PaddleOCR", sha256 ở đó)
PYTHONPATH=. envs/paddle/bin/python -m benchmark.run --model paddleocr_orig --split test
PYTHONPATH=. envs/paddle/bin/python -m benchmark.run --model paddleocr_ft   --split test
# 3. VietOCR gốc / 4. VietOCR fine-tune (trọng số theo mục "Fine-tune VietOCR")
PYTHONPATH=. envs/vietocr/bin/python -m benchmark.run --model vietocr --split test
VIETOCR_FT_WEIGHTS=work/vietocr_ft/best.pth PYTHONPATH=. envs/vietocr/bin/python -m benchmark.run --model vietocr_ft --split test
```
- **DeepSeek-OCR:** không chạy cục bộ (FP16 cần > 6 GB VRAM); chạy trên Kaggle T4 bằng notebook `docs/research/deepseek-full.ipynb`, xem [docs/research/deepseek-ocr.md](docs/research/deepseek-ocr.md). Bảng chỉ kiểm lại số từ `predictions.csv`.
- **Luật:** hàm thuần trên `predictions.csv` của run OCR; ghép bảng bằng `benchmark.final_table` (dòng `|rules` dùng `PARAMS`, `|rules:{...}` đặt tham số tường minh):
  ```bash
  python -m benchmark.final_table \
    --row "PaddleOCR gốc|results/paddleocr_orig-test-20261206-215646" \
    --row 'PaddleOCR gốc + luật|results/paddleocr_orig-test-20261206-215646|rules:{"min_count":2,"lam":1.5,"margin":14.0}' \
    --row "PaddleOCR fine-tune|results/paddleocr_ft-test-20261219-234630" \
    --row "PaddleOCR fine-tune + luật|results/paddleocr_ft-test-20261219-234630|rules"
  ```
  (đủ 8 dòng: thêm các `--row` còn lại; kết quả mặc định ghi `results/TABLE_FINAL.md`.)
- **LLM (DeepSeek, chỉ câu nghi ngờ):** cần khóa API, nhập bằng `read -s`, không ghi vào file; chi phí ~0,01 USD mỗi lần chạy. Chạy trên **val** trước:
  ```bash
  read -s DEEPSEEK_API_KEY && export DEEPSEEK_API_KEY
  PYTHONPATH=. .venv/bin/python -m benchmark.llm_report results/<run paddleocr_ft val> --mode eval --only-suspect --save
  ```
  Dòng test của bảng là đúng một lần chạy cố ý (thêm `--allow-test` chỉ khi chạy lại test có chủ đích; kết quả đã lưu ở `results/paddleocr_ft+llm-test-...`).

Demo và tài liệu: [web/README.md](web/README.md) (demo web), [docs/setup-demo-windows.md](docs/setup-demo-windows.md) (cài demo trên Windows), [docs/report/error-analysis.md](docs/report/error-analysis.md).

**Về sửa dấu:** chỉ khoảng 17–23% lỗi ký tự của VietOCR gốc là thuần dấu (1262/5472 trên val, tính cả đ↔d và dấu mũ/râu), nên bộ sửa có trần cải thiện thấp: trên test chỉ giảm WER 0,1247 → 0,1234, CER không đổi. Trên VietOCR fine-tune (CER val 0,0030) mọi tham số đều làm xấu đi (nhãn có chính tả cổ như "nghiã"), nên `PARAMS` được chốt no-op (T-18).
