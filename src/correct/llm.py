"""Sửa lỗi chính tả và dấu tiếng Việt bằng DeepSeek LLM (T-19).

Đọc cấu hình từ biến môi trường (không ghi khóa vào mã nguồn):
- DEEPSEEK_API_KEY  : khóa API (bắt buộc nếu gọi api.deepseek.com)
- DEEPSEEK_BASE_URL : mặc định https://api.deepseek.com
- DEEPSEEK_MODEL    : mặc định deepseek-flash
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

from src.eval.metrics import edit_distance, norm

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"

DEFAULT_PROMPT = (
    "Bạn là công cụ sửa lỗi dấu và chính tả tiếng Việt cho đầu ra OCR sách cổ/cận đại. "
    "Chỉ sửa lỗi dấu và lỗi nhận dạng ký tự hiển nhiên; giữ nguyên từ cổ, tên riêng, "
    "chữ số, dấu câu, hoa/thường và đúng số từ của câu gốc. "
    "Nếu câu đã đúng hoặc không chắc chắn, giữ nguyên nguyên văn. "
    "CHỈ trả về đúng một dòng văn bản kết quả, KHÔNG giải thích, KHÔNG thêm bớt từ."
)

# Ngưỡng lớp bảo vệ mặc định (có thể chỉnh lại trên 300 dòng val ở benchmark/llm_report.py)
DEFAULT_GUARD = {
    "max_len_ratio_diff": 0.15,
    "max_word_diff": 0,
    "max_cer_diff": 0.35,
}

_THINK_RE = re.compile(r"</?think>", re.IGNORECASE)
_EXPLAIN_RE = re.compile(
    r"^(câu đã sửa|văn bản đã sửa|kết quả|giải thích|lưu ý|sửa lại|"
    r"note:|here is|corrected|okay,|sure[,:])",
    re.IGNORECASE,
)


def validate_output(src: str, raw: str | None, guard: dict | None = None) -> tuple[str, str | None]:
    """Kiểm tra đầu ra LLM. Trả về (văn_bản_NFC, lý_do_bị_chặn_hoặc_None)."""
    cfg = {**DEFAULT_GUARD, **(guard or {})}
    src_nfc = norm(src)
    core = src_nfc.strip()
    if not core:
        return src_nfc, None

    if raw is None or not raw.strip():
        return src_nfc, "empty"

    cleaned = norm(raw.strip())
    if _THINK_RE.search(cleaned):
        return src_nfc, "think_tag"
    if "```" in cleaned or "\n" in cleaned or "\r" in cleaned:
        return src_nfc, "multiline"
    if _EXPLAIN_RE.search(cleaned):
        return src_nfc, "explanation"

    src_words = core.split()
    out_words = cleaned.split()
    if abs(len(out_words) - len(src_words)) > cfg["max_word_diff"]:
        return src_nfc, "word_count"

    len_ratio = abs(len(cleaned) - len(core)) / max(len(core), 1)
    if len_ratio > cfg["max_len_ratio_diff"]:
        return src_nfc, "len_ratio"

    cer_diff = edit_distance(core, cleaned) / max(len(core), 1)
    if cer_diff > cfg["max_cer_diff"]:
        return src_nfc, "too_different"

    lead = src_nfc[: len(src_nfc) - len(src_nfc.lstrip())]
    trail = src_nfc[len(src_nfc.rstrip()) :]
    return norm(f"{lead}{cleaned}{trail}"), None


def call_llm(
    text: str,
    *,
    prompt: str = DEFAULT_PROMPT,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 30.0,
    retries: int = 2,
) -> tuple[str, dict]:
    """Gọi endpoint /chat/completions chuẩn OpenAI (DeepSeek API hoặc Ollama /v1)."""
    url_base = (base_url or os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    model_name = model or os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL
    key = api_key if api_key is not None else os.environ.get("DEEPSEEK_API_KEY", "")

    if "api.deepseek.com" in url_base and not key:
        raise RuntimeError("Thiếu biến môi trường DEEPSEEK_API_KEY để gọi DeepSeek API.")

    payload = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": max(64, len(text) * 3),
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": text},
        ],
    }
    if "api.deepseek.com" in url_base:
        payload["thinking"] = {"type": "disabled"}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    endpoint = f"{url_base}/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    last_err = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            return content, usage
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as err:
            last_err = err
            if isinstance(err, urllib.error.HTTPError) and err.code not in (429, 500, 502, 503, 504):
                raise
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Gọi LLM thất bại sau {retries + 1} lần thử: {last_err}")


def correct_detail(
    text: str,
    *,
    prompt: str = DEFAULT_PROMPT,
    guard: dict | None = None,
    caller=None,
) -> dict:
    """Sửa một dòng văn bản và trả về đầy đủ thông tin để đánh giá/thống kê."""
    src_nfc = norm(text)
    if not src_nfc.strip():
        return {
            "text": src_nfc,
            "raw": "",
            "blocked_reason": None,
            "changed": False,
            "elapsed": 0.0,
            "usage": {},
        }

    fn = caller or (lambda t: call_llm(t, prompt=prompt))
    t0 = time.perf_counter()
    raw, usage = fn(src_nfc)
    elapsed = time.perf_counter() - t0

    fixed, reason = validate_output(src_nfc, raw, guard=guard)
    return {
        "text": fixed,
        "raw": raw or "",
        "blocked_reason": reason,
        "changed": fixed != src_nfc,
        "elapsed": elapsed,
        "usage": usage or {},
    }


def correct(text: str) -> str:
    """Hợp đồng chung cùng chữ ký với src.correct.rules.correct."""
    return correct_detail(text)["text"]