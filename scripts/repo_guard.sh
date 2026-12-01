#!/usr/bin/env bash
# Chặn dữ liệu/trọng số/file lớn lọt vào git. Chạy trong CI (job repo-guard) và pre-commit.
set -u
fail=0
max=$((5 * 1024 * 1024))
while IFS= read -r f; do
  [ -f "$f" ] || continue
  size=$(stat -c %s "$f")
  if [ "$size" -gt "$max" ]; then echo "::error::$f nặng hơn 5 MB ($size B)"; fail=1; fi
done < <(git ls-files)
bad=$(git ls-files | grep -E '(\.zip$|\.pt$|\.pth$|\.ckpt$|\.onnx$|Zone\.Identifier$|^my-docs/|^work/|(^|/)images/)' || true)
if [ -n "$bad" ]; then echo "::error::File cấm trong git:"; echo "$bad"; fail=1; fi
exit $fail
