"""Đánh giá và chạy sửa lỗi bằng DeepSeek LLM trên kết quả OCR val/test (T-19).

Ví dụ:
  # 1. Xem trước số dòng nghi sai (không gọi API)
  python -m benchmark.llm_report results/vietocr_ft-val-20261209-222750 --mode tune300 --dry-run

  # 2. Chỉnh prompt / ngưỡng bảo vệ trên 300 dòng val cố định
  python -m benchmark.llm_report results/vietocr_ft-val-20261209-222750 --mode tune300

  # 3. Chạy toàn bộ val và lưu Result Card
  python -m benchmark.llm_report results/vietocr_ft-val-20261209-222750 --mode eval --save

  # 4. Chạy test ĐÚNG MỘT LẦN và lưu Result Card
  python -m benchmark.llm_report results/vietocr_ft-test-20261209-225913 --mode eval --allow-test --save
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

from src.correct import llm, rules
from src.eval.metrics import all_metrics, cer, norm

DEFAULT_CACHE = Path("work/llm_cache.jsonl")


def load_run(run_dir: str | Path) -> tuple[dict, list[dict]]:
    run = Path(run_dir)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    with open(run / "predictions.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return meta, rows


def select_tune300(rows: list[dict], seed: int = 42, k: int = 300) -> list[dict]:
    """Chọn cố định k dòng từ val theo seed để chỉnh prompt và ngưỡng."""
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(rows)), min(k, len(rows))))
    return [rows[i] for i in idx]


def is_suspect(text: str, uni: dict[str, int], min_count: int = 2) -> bool:
    """Dòng có ít nhất một âm tiết ngoài từ điển hoặc hiếm (< min_count)."""
    toks = rules.tokens(text)
    return any(uni.get(w, 0) < min_count for w in toks)


def _cache_key(model: str, prompt: str, text: str) -> str:
    h = hashlib.sha256(f"{model}\n{prompt}\n{text}".encode()).hexdigest()
    return h


def load_cache(path: Path) -> dict[str, tuple[str, dict]]:
    cache: dict[str, tuple[str, dict]] = {}
    if not path.exists():
        return cache
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            cache[item["key"]] = (item["raw"], item.get("usage") or {})
    return cache


def append_cache(path: Path, key: str, raw: str, usage: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "raw": raw, "usage": usage}, ensure_ascii=False) + "\n")


def worst_examples(refs: list[str], hyps: list[str], fixed: list[str], k: int = 20) -> list[tuple]:
    """Top k ví dụ mà LLM làm CER dòng tăng nhiều nhất."""
    bad = [
        (cer([r], [f]) - cer([r], [h]), r, h, f)
        for r, h, f in zip(refs, hyps, fixed)
    ]
    return sorted((b for b in bad if b[0] > 0), reverse=True)[:k]


def evaluate_rows(
    rows: list[dict],
    *,
    prompt: str = llm.DEFAULT_PROMPT,
    guard: dict | None = None,
    only_suspect: bool = False,
    uni: dict[str, int] | None = None,
    suspect_min_count: int = 2,
    caller=None,
    cache_path: Path | None = None,
    model_name: str = llm.DEFAULT_MODEL,
) -> tuple[dict, list[dict]]:
    cache = load_cache(cache_path) if cache_path else {}
    blocked_reasons: Counter = Counter()
    total_sec = 0.0
    n_sent = 0
    prompt_tokens = 0
    completion_tokens = 0

    refs: list[str] = []
    hyps: list[str] = []
    fixed_list: list[str] = []
    out_rows: list[dict] = []

    for row in rows:
        path = row["path"]
        ref = row["label"]
        hyp = row["prediction"]
        refs.append(ref)
        hyps.append(hyp)

        send = True
        if only_suspect:
            if uni is None:
                raise RuntimeError("Cần từ vựng uni khi bật --only-suspect.")
            send = is_suspect(hyp, uni, min_count=suspect_min_count)

        if not send or not norm(hyp).strip():
            fixed = norm(hyp)
        else:
            n_sent += 1
            key = _cache_key(model_name, prompt, norm(hyp))
            if key in cache:
                raw, usage = cache[key]
                fixed, reason = llm.validate_output(hyp, raw, guard=guard)
                elapsed = 0.0
            else:
                res = llm.correct_detail(hyp, prompt=prompt, guard=guard, caller=caller)
                fixed = res["text"]
                reason = res["blocked_reason"]
                elapsed = res["elapsed"]
                usage = res["usage"]
                if cache_path:
                    append_cache(cache_path, key, res["raw"], usage)
                    cache[key] = (res["raw"], usage)

            total_sec += elapsed
            prompt_tokens += int(usage.get("prompt_tokens", 0))
            completion_tokens += int(usage.get("completion_tokens", 0))
            if reason:
                blocked_reasons[reason] += 1

        fixed_list.append(fixed)
        out_rows.append({"path": path, "label": ref, "prediction": fixed})

    before = all_metrics(refs, hyps)
    after = all_metrics(refs, fixed_list)

    correct_before = sum(norm(r) == norm(h) for r, h in zip(refs, hyps))
    correct_broken = sum(
        norm(r) == norm(h) and norm(f) != norm(r)
        for r, h, f in zip(refs, hyps, fixed_list)
    )
    blocked_total = sum(blocked_reasons.values())

    metrics = {
        **after,
        "before": before,
        "after": after,
        "n_sent": n_sent,
        "correct_before": correct_before,
        "correct_broken": correct_broken,
        "correct_broken_rate": correct_broken / max(correct_before, 1),
        "blocked_count": blocked_total,
        "blocked_rate": blocked_total / max(n_sent, 1),
        "blocked_by_reason": dict(blocked_reasons),
        "total_sec": round(total_sec, 4),
        "sec_per_line_all": round(total_sec / max(len(rows), 1), 4),
        "sec_per_line_sent": round(total_sec / max(n_sent, 1), 4),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
    return metrics, out_rows


def _git_info() -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return commit, dirty
    except (subprocess.SubprocessError, OSError):
        return "unknown", True


def save_result_card(
    out_dir: Path,
    *,
    run_id: str,
    model_label: str,
    llm_model: str,
    source_meta: dict,
    split: str,
    limit: int | None,
    selected_paths: list[str] | None,
    prompt: str,
    guard: dict,
    only_suspect: bool,
    suspect_min_count: int,
    metrics: dict,
    out_rows: list[dict],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    commit, dirty = _git_info()
    meta = {
        "run_id": run_id,
        "model": model_label,
        "weights": f"{source_meta.get('weights', 'unknown')}+llm:{llm_model}",
        "source_run": source_meta.get("run_id"),
        "command": "python -m benchmark.llm_report " + " ".join(sys.argv[1:]),
        "commit": commit,
        "dirty": dirty,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "seed": 42,
        "split": split,
        "limit": limit,
        "n": len(out_rows),
        "n_sent": metrics["n_sent"],
        "split_sha256": source_meta.get("split_sha256"),
        "prompt": prompt,
        "guard": guard,
        "only_suspect": only_suspect,
        "suspect_min_count": suspect_min_count if only_suspect else None,
        "selected_paths": selected_paths,
        "hardware": {
            "cpu": platform.machine(),
            "python": platform.python_version(),
            "os": platform.platform(),
            "gpu": "API / CPU",
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "prediction"])
        w.writeheader()
        w.writerows(out_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="Thư mục run OCR đầu vào (vd: results/vietocr_ft-val-...)")
    ap.add_argument("--mode", choices=["tune300", "eval"], default="tune300")
    ap.add_argument("--allow-test", action="store_true", help="Bắt buộc bật khi chạy split=test")
    ap.add_argument("--only-suspect", action="store_true", help="Chỉ gửi dòng có từ hiếm/ngoài từ điển")
    ap.add_argument("--suspect-min-count", type=int, default=2)
    ap.add_argument("--data", default=str(rules.DATA), help="Thư mục chứa vi_syllables.txt nếu chưa có cache")
    ap.add_argument("--prompt-file", help="Đường dẫn file text chứa prompt thay thế")
    ap.add_argument("--max-len-ratio-diff", type=float, default=llm.DEFAULT_GUARD["max_len_ratio_diff"])
    ap.add_argument("--max-word-diff", type=int, default=llm.DEFAULT_GUARD["max_word_diff"])
    ap.add_argument("--max-cer-diff", type=float, default=llm.DEFAULT_GUARD["max_cer_diff"])
    ap.add_argument("--examples", type=int, default=20)
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--save", action="store_true", help="Lưu Result Card vào results/")
    ap.add_argument("--prefix", help="Tên tiền tố thư mục kết quả (mặc định: <model>+llm)")
    ap.add_argument("--dry-run", action="store_true", help="Chỉ thống kê số dòng sẽ gửi, không gọi LLM")
    a = ap.parse_args()

    src_meta, rows = load_run(a.run)
    split = src_meta["split"]
    if a.mode == "tune300" and split != "val":
        raise SystemExit(f"--mode tune300 chỉ được phép chạy trên val, nhận được split={split}")
    if split == "test" and not a.allow_test:
        raise SystemExit("Chặn chạy test ngoài ý muốn. Truyền --allow-test khi đã chốt prompt/ngưỡng trên val.")

    selected_paths = None
    limit = None
    if a.mode == "tune300":
        rows = select_tune300(rows, seed=42, k=300)
        selected_paths = [r["path"] for r in rows]
        limit = len(rows)

    uni = None
    if a.only_suspect:
        if not rules.CACHE.exists():
            rules.build(data=a.data)
        uni = rules._model()["uni"]

    if a.dry_run:
        n_send = sum(is_suspect(r["prediction"], uni, a.suspect_min_count) for r in rows) if a.only_suspect else len(rows)
        print(json.dumps({"split": split, "mode": a.mode, "total_rows": len(rows), "n_would_send": n_send}, ensure_ascii=False))
        return

    prompt = Path(a.prompt_file).read_text(encoding="utf-8").strip() if a.prompt_file else llm.DEFAULT_PROMPT
    guard = {
        "max_len_ratio_diff": a.max_len_ratio_diff,
        "max_word_diff": a.max_word_diff,
        "max_cer_diff": a.max_cer_diff,
    }
    model_name = os.environ.get("DEEPSEEK_MODEL") or llm.DEFAULT_MODEL
    metrics, out_rows = evaluate_rows(
        rows,
        prompt=prompt,
        guard=guard,
        only_suspect=a.only_suspect,
        uni=uni,
        suspect_min_count=a.suspect_min_count,
        cache_path=Path(a.cache) if a.cache else None,
        model_name=model_name,
    )

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    refs = [r["label"] for r in rows]
    hyps = [r["prediction"] for r in rows]
    fixed = [r["prediction"] for r in out_rows]
    print(f"\n=== TOP {a.examples} VÍ DỤ TỆ NHẤT ===")
    for d, r, h, f in worst_examples(refs, hyps, fixed, a.examples):
        print(f"+{d:.4f}\n  nhãn : {r}\n  OCR  : {h}\n  LLM  : {f}")

    if a.save:
        prefix = a.prefix or f"{src_meta['model']}+llm"
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        tag = f"{split}300" if a.mode == "tune300" else split
        run_id = f"{prefix}-{tag}-{ts}"
        out_dir = Path("results") / run_id
        save_result_card(
            out_dir,
            run_id=run_id,
            model_label=prefix,
            llm_model=model_name,
            source_meta=src_meta,
            split=split,
            limit=limit,
            selected_paths=selected_paths,
            prompt=prompt,
            guard=guard,
            only_suspect=a.only_suspect,
            suspect_min_count=a.suspect_min_count,
            metrics=metrics,
            out_rows=out_rows,
        )
        print(f"\nĐã lưu Result Card tại: {out_dir}")


if __name__ == "__main__":
    main()