import csv
import json

import pytest

from benchmark.final_table import make_row


def _run(tmp_path, split="test", hyp="toi hoc"):
    (tmp_path / "splits").mkdir(exist_ok=True)
    for s in ("val", "test"):
        (tmp_path / "splits" / f"{s}.txt").write_text("images/a.jpg\n", encoding="utf-8")
    d = tmp_path / "r"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"split": split}), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps({"cer": 2 / 7, "sec_per_image": 0.5}), encoding="utf-8")
    with open(d / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "prediction"])
        w.writerow(["images/a.jpg", "tôi học", hyp])
    return str(d)


def test_na_row_kept():
    row, meta = make_row("PaddleOCR FT|NA:không đạt")
    assert "không đạt" in row and meta is None


def test_run_row_and_rules_row(tiny, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = _run(tmp_path)
    row, meta = make_row(f"VietOCR|{src}")
    assert "0.28571" in row and meta["split"] == "test"
    row2, _ = make_row(f"VietOCR + luật|{src}|rules")
    assert "0.00000" in row2  # tiny: correct("toi hoc") == "tôi học"


def test_rejects_val_run_and_stale_metrics(tmp_path):
    with pytest.raises(AssertionError):
        make_row(f"x|{_run(tmp_path, split='val')}")
    (tmp_path / "r" / "metrics.json").write_text(json.dumps({"cer": 0.9}), encoding="utf-8")
    with pytest.raises(AssertionError):
        make_row(f"x|{tmp_path / 'r'}")


def test_missing_run_shows_chua_co(tmp_path):
    row, meta = make_row(f"X|{tmp_path / 'khong-co'}")
    assert "chưa có" in row and meta is None


def test_explicit_params_and_val_split(tiny, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = _run(tmp_path, split="val")
    (tmp_path / "r" / "metrics.json").write_text(json.dumps({"cer": 2 / 7}), encoding="utf-8")
    row, _ = make_row(f'X + luật|{src}|rules:{{"min_count": 2}}', split="val")
    assert "0.00000" in row and '{"min_count": 2}' in row
    with pytest.raises(AssertionError):
        make_row(f"X|{src}|bogus", split="val")
