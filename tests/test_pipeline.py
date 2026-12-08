import json

import pytest

from benchmark.correct_report import evaluate, load
from src import pipeline
from src.correct import rules


class FakeOCR:
    def predict(self, paths):
        return ["toi hoc" for _ in paths]


def test_pipeline_returns_str(tiny, tmp_path):
    assert pipeline.run(tmp_path / "x.jpg", model=FakeOCR()) == "tôi học"


def test_report_refuses_test_split(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"split": "test"}), encoding="utf-8")
    with pytest.raises(SystemExit):
        load(tmp_path)


def test_evaluate_improves(tiny):
    m, fixed = evaluate(["tôi học"], ["toi hoc"])
    assert m["cer_after"] < m["cer_before"] and fixed == ["tôi học"]
    assert m["clean_changed"] == 0
    assert rules.correct("tôi") == "tôi"


def test_pipeline_blank_image_no_crash(tiny, tmp_path):
    from PIL import Image

    img = tmp_path / "blank.jpg"
    Image.new("RGB", (200, 32), "white").save(img)

    class EmptyOCR:
        def predict(self, paths):
            assert all(__import__("pathlib").Path(p).is_file() for p in paths)
            return [""]

    assert pipeline.run(img, model=EmptyOCR()) == ""


def test_default_ocr_is_best_on_val():
    assert pipeline.DEFAULT_OCR == "vietocr"  # CER val 0.0365 < paddleocr_orig 0.133 (T-08)
