# Implementation Plan: MVP — OCR + sửa lỗi bằng luật

**Feature**: `001-mvp-ocr-correction` · **Spec**: [spec.md](./spec.md) · **Kế hoạch điều phối 3 phiên**: `../../PLAN.md`

## Kỹ thuật
- **Ngôn ngữ**: Python 3.12; môi trường chung `.venv/` (metric, split, sửa lỗi); môi trường riêng `envs/paddle/`, `envs/vietocr/`.
- **Kiểm thử**: pytest; CI chạy trên CPU với `tests/fixtures/` nhỏ, không cần dữ liệu thật hay GPU.
- **Phần cứng**: RTX 3050 6 GB dùng chung, khóa `handoff/GPU.lock`.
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
  eval/metrics.py         # T-04 (tester)
  ocr/{paddleocr_orig,vietocr}.py   # T-06, T-07
  correct/rules.py        # T-09
  pipeline.py             # T-12
benchmark/run.py          # T-05 (tester)
tests/                    # tester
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
| Tranh GPU giữa coder và tester | Job lỗi OOM | khóa `handoff/GPU.lock` |
