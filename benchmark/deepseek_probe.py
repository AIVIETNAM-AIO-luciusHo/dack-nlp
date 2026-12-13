"""Thử DeepSeek-OCR trên 20 dòng validation của issue #35."""

import argparse
import csv
import json
import shlex
import sys
import tempfile
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from benchmark.run import SEED, _cmd, hardware, load_split, sha256
from src.eval.metrics import all_metrics, norm

MODEL = "deepseek-ai/DeepSeek-OCR"
REVISION = "9f30c71f441d010e5429c532364a86705536c53a"


def fp16_snapshot(directory):
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(MODEL, revision=REVISION, local_dir=directory,
                                  allow_patterns=["*.py", "*.json", "*.safetensors", "*.model", "*.txt"]))
    implementation = root / "modeling_deepseekocr.py"
    source = implementation.read_text(encoding="utf-8")
    if "torch.bfloat16" not in source:
        raise RuntimeError("Expected BF16 casts in the pinned model implementation")
    implementation.write_text(source.replace("torch.bfloat16", "torch.float16"), encoding="utf-8")
    return root


def probe(data, mode, model_source=MODEL):
    import torch
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    paths, refs = load_split(data, "splits", "val", limit=20)
    if len(set(paths)) != 20 or not all((data / path).is_file() for path in paths):
        raise ValueError("Cần đủ 20 ảnh val có nhãn.")
    if not torch.cuda.is_available():
        raise RuntimeError("DeepSeek-OCR cần GPU CUDA.")
    options = {"revision": REVISION, "trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained(model_source, **options)
    quant = None
    if mode in ("4bit", "8bit"):
        quant = BitsAndBytesConfig(
            load_in_4bit=mode == "4bit",
            load_in_8bit=mode == "8bit",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    torch.cuda.reset_peak_memory_stats()
    model = AutoModel.from_pretrained(
        model_source,
        **options,
        torch_dtype=torch.float16 if mode == "fp16" else torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
        use_safetensors=True,
        quantization_config=quant,
    ).eval()
    preds = []
    with tempfile.TemporaryDirectory() as scratch, torch.inference_mode():
        torch.cuda.synchronize()
        start = time.perf_counter()
        for path in paths:
            pred = model.infer(
                tokenizer,
                prompt="<image>\nFree OCR.",
                image_file=str(data / path),
                output_path=scratch,
                base_size=640,
                image_size=640,
                crop_mode=False,
                eval_mode=True,
            )
            if not isinstance(pred, str):
                raise TypeError(f"infer() thiếu chuỗi dự đoán cho {path}")
            preds.append(pred)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    metrics = all_metrics(refs, preds)
    metrics.update(
        sec_per_image=elapsed / len(paths),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    )
    exact = [norm(r) == norm(p) for r, p in zip(refs, preds)]
    indices = [i for i, ok in enumerate(exact) if ok][:2]
    indices += [i for i, ok in enumerate(exact) if not ok][: 5 - len(indices)]
    indices += [i for i in range(len(paths)) if i not in indices][: 5 - len(indices)]
    metrics["examples"] = [
        {"path": paths[i], "label": refs[i], "prediction": preds[i], "exact": exact[i]}
        for i in indices
    ]
    return metrics, zip(paths, refs, preds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--mode", choices=["fp16", "bf16", "8bit", "4bit"], required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    a = parser.parse_args()
    commit = _cmd("git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD")
    if not commit:
        parser.error("Run the probe from a Git checkout so meta.json can identify the revision.")
    out = a.out / f"deepseek-ocr-val20-{a.mode}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    out.mkdir(parents=True)
    meta = {
        "model": MODEL,
        "revision": REVISION,
        "mode": a.mode,
        "split": "val",
        "limit": 20,
        "seed": SEED,
        "split_sha256": sha256("splits/val.txt"),
        "hardware": hardware(),
        "commit": commit,
        "command": shlex.join(
            ["python", "-m", "benchmark.deepseek_probe", *sys.argv[1:]]
        ),
    }
    try:
        meta["packages"] = {
            pkg: version(pkg)
            for pkg in (
                "torch",
                "torchvision",
                "transformers",
                "accelerate",
                "bitsandbytes",
            )
        }
        with tempfile.TemporaryDirectory() as scratch:
            source = fp16_snapshot(scratch) if a.mode == "fp16" else MODEL
            metrics, rows = probe(a.data, a.mode, source)
        with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "label", "prediction"])
            writer.writerows(rows)
        (out / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        meta["status"] = "ok"
    except Exception as exc:
        meta.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        (out / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(out)


if __name__ == "__main__":
    main()
