# Implementation Plan: MVP — OCR + sửa lỗi bằng luật

**Feature**: `001-mvp-ocr-correction` · **Spec**: [spec.md](./spec.md) · **Issue**: GitHub `#2`–`#15`

## Kỹ thuật
- **Ngôn ngữ**: Python 3.12; môi trường chung `.venv/` (metric, split, sửa lỗi); môi trường riêng `envs/paddle/`, `envs/vietocr/`.
- **Kiểm thử**: pytest; CI chạy trên CPU với `tests/fixtures/` nhỏ, không cần dữ liệu thật hay GPU.
- **Phần cứng**: RTX 3050 6 GB dùng chung, một job GPU tại một thời điểm.
- **Dữ liệu**: `my-docs/data/data/` chỉ đọc; 70.355 ảnh dòng, tất cả có nhãn.

## Kiểm tra theo hiến pháp
| Nguyên tắc | Cách đáp ứng |
|---|---|
| I Tái lập | `results/<run-id>/meta.json` bắt buộc; T-13 tái chạy 50 mẫu |
| II Test | split commit ở T-03; T-10 chỉnh luật chỉ trên val; test chỉ ở T-08/T-13 |
| III Hợp đồng | `src/ocr/<tên>.py::Model`, `src/correct/<tên>.py::correct` |
| IV Dữ liệu | `.gitignore` (T-01) + job CI `repo-guard` |
| V Đơn giản | không finetune, không LLM trong MVP |

## Cấu trúc mã
```text
src/
  data/split.py           # T-03
  eval/metrics.py         # T-04
  ocr/{paddleocr_orig,vietocr}.py   # T-06, T-07
  correct/rules.py        # T-09
  pipeline.py             # T-12
benchmark/run.py          # T-05
tests/
splits/{train,val,test}.txt
results/<run-id>/ , results/MVP_TABLE.md
envs/<tên>/requirements.txt
```

## Rủi ro
| Rủi ro | Ảnh hưởng | Xử lý |
|---|---|---|
| "PaddleOCRv6" không có | Dòng bảng sai tên | T-06 xác minh, leader báo người dùng |
| Xung đột phiên bản Paddle/PyTorch | Adapter không chạy | venv riêng mỗi mô hình |
| Dòng liền kề cùng trang rơi vào train và test | CER lạc quan | T-02 kiểm tra, T-03 gom theo nhãn trùng; leader xem báo cáo T-02 trước khi chốt |
| Tranh GPU giữa các job | Job lỗi OOM | một job GPU một lúc, báo trong issue |

## Hợp đồng chung
- **Split** (T-03, bất biến): seed 42, train 90% / val 5% / test 5%; nhãn trùng cùng một tập; `splits/*.txt` được commit. Val để chọn mô hình/chỉnh tham số, test chỉ để điền bảng cuối.
- **CER** mức corpus = Σ khoảng cách Levenshtein ký tự ÷ Σ độ dài nhãn; chuẩn hóa NFC cả hai phía; không đổi hoa/thường, không bỏ dấu câu. Báo kèm WER (tách khoảng trắng) và exact-match.
- **Mô hình OCR**: `src/ocr/<tên>.py` có `class Model` với `predict(self, paths: list[str]) -> list[str]` (cùng độ dài, thứ tự với `paths`); chạy chế độ chỉ nhận dạng.
- **Bộ sửa lỗi**: `src/correct/<tên>.py` có `correct(text: str) -> str`, hàm thuần, không đọc test.
- **Kết quả** `results/<run-id>/`: `meta.json` (mô hình + phiên bản/hash trọng số, lệnh, commit, seed, hash split, phần cứng), `metrics.json`, `predictions.csv` (`path,label,prediction`). Thiếu `meta.json` thì không tính.
- **Dữ liệu** `my-docs/data/data/` chỉ đọc; bỏ qua mọi `*:Zone.Identifier`.
