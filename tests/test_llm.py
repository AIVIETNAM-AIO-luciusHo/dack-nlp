"""Kiểm thử hợp đồng và lớp bảo vệ của src/correct/llm.py và benchmark/llm_report.py (T-19)."""
import unicodedata

from benchmark import llm_report
from src.correct import llm


def test_validate_output_accepts_clean_diacritic_fix():
    fixed, reason = llm.validate_output("toi di hoc", "tôi đi học")
    assert reason is None
    assert fixed == "tôi đi học"
    assert unicodedata.is_normalized("NFC", fixed)


def test_validate_output_blocks_bad_responses():
    src = "một ngọn núi nhỏ"
    assert llm.validate_output(src, "") == (src, "empty")
    assert llm.validate_output(src, "<think>suy nghĩ</think> một ngọn núi nhỏ") == (src, "think_tag")
    assert llm.validate_output(src, "một ngọn núi nhỏ\ngiải thích thêm") == (src, "multiline")
    assert llm.validate_output(src, "Câu đã sửa: một ngọn núi nhỏ") == (src, "explanation")
    assert llm.validate_output(src, "một ngọn núi rất là nhỏ") == (src, "word_count")
    assert llm.validate_output(src, "hoàn toàn khác hẳn") == (src, "too_different")


def test_correct_contract_and_empty_input(monkeypatch):
    called = False

    def fake_call(text, **kwargs):
        nonlocal called
        called = True
        return "tôi đi học", {"prompt_tokens": 10, "completion_tokens": 5}

    monkeypatch.setattr(llm, "call_llm", fake_call)
    assert llm.correct("   ") == "   "
    assert not called

    nfd = unicodedata.normalize("NFD", "toi di hoc")
    out = llm.correct(nfd)
    assert called
    assert out == "tôi đi học"
    assert unicodedata.is_normalized("NFC", out)


def test_evaluate_rows_metrics_and_filter():
    rows = [
        {"path": "images/1.jpg", "label": "tôi đi học", "prediction": "toi di hoc"},
        {"path": "images/2.jpg", "label": "trời nắng", "prediction": "trời nắng"},
        {"path": "images/3.jpg", "label": "nhà cửa", "prediction": "nhà cửa"},
    ]
    fake_map = {
        "toi di hoc": ("tôi đi học", {"prompt_tokens": 10, "completion_tokens": 4}),
        "trời nắng": ("trời nâng", {"prompt_tokens": 8, "completion_tokens": 3}),
        "nhà cửa": ("Câu đã sửa: nhà cửa", {"prompt_tokens": 8, "completion_tokens": 6}),
    }

    metrics, out_rows = llm_report.evaluate_rows(
        rows,
        caller=lambda t: fake_map[t],
    )
    assert metrics["n"] == 3
    assert metrics["n_sent"] == 3
    assert metrics["correct_before"] == 2
    assert metrics["correct_broken"] == 1
    assert metrics["blocked_count"] == 1
    assert metrics["blocked_by_reason"] == {"explanation": 1}
    assert out_rows[0]["prediction"] == "tôi đi học"
    assert out_rows[1]["prediction"] == "trời nâng"
    assert out_rows[2]["prediction"] == "nhà cửa"


def test_estimate_usage_and_cost():
    rows = [
        {"path": "images/1.jpg", "label": "tôi đi học", "prediction": "toi di hoc"},
        {"path": "images/2.jpg", "label": "trời nắng", "prediction": "trời nắng"},
    ]
    est = llm_report.estimate_usage(rows, only_suspect=False, price_in=0.15, price_out=0.60)
    assert est["n_would_send"] == 2
    assert est["est_prompt_tokens"] > 0
    assert est["est_completion_tokens"] > 0
    assert est["est_cost_usd"] >= 0