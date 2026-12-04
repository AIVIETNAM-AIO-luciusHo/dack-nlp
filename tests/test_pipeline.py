import json

import pytest

from benchmark.correct_report import evaluate, load
from src import pipeline
from src.correct import rules
from tests.test_rules import tiny  # noqa: F401  (fixture)


class FakeOCR:
    def predict(self, paths):
        return ["toi hoc" for _ in paths]


def test_pipeline_returns_str(tiny, tmp_path):  # noqa: F811
    assert pipeline.run(tmp_path / "x.jpg", model=FakeOCR()) == "tôi học"


def test_report_refuses_test_split(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"split": "test"}), encoding="utf-8")
    with pytest.raises(SystemExit):
        load(tmp_path)


def test_evaluate_improves(tiny):  # noqa: F811
    m, fixed = evaluate(["tôi học"], ["toi hoc"])
    assert m["cer_after"] < m["cer_before"] and fixed == ["tôi học"]
    assert m["clean_changed"] == 0
    assert rules.correct("tôi") == "tôi"
