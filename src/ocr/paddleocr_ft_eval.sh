#!/bin/bash
# Xuất checkpoint PaddleOCR rồi đo CER val qua benchmark (không đụng test).
# Chạy từ gốc repo: src/ocr/paddleocr_ft_eval.sh <checkpoint_không_đuôi> [số_ảnh_val=300; 0 = đủ 3518] [config]
# Ví dụ: src/ocr/paddleocr_ft_eval.sh work/ft/out_s3/latest 300
set -e
ROOT=$PWD
CK=$(realpath "$1"); N=${2:-300}; CFG=$(realpath "${3:-src/ocr/paddleocr_ft_latin.yml}")
OUT=${INFER_DIR:-$ROOT/work/ft/infer_eval}
PY=$ROOT/envs/paddle/bin/python
(cd "${PADDLEOCR_DIR:-work/PaddleOCR}" && PYTHONPATH=. "$PY" tools/export_model.py -c "$CFG" \
  -o Global.pretrained_model="$CK" Global.save_inference_dir="$OUT" >/dev/null)
LIMIT=(); [ "$N" != 0 ] && LIMIT=(--limit "$N")
PADDLE_FT_NAME=${PADDLE_FT_NAME:-latin_PP-OCRv5_mobile_rec} PADDLE_FT_DIR=$OUT PYTHONPATH=. "$PY" -m benchmark.run \
  --model paddleocr_ft --split val "${LIMIT[@]}" 2>&1 | tail -1
sha256sum "$CK.pdparams"
