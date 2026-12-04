import json

from benchmark.run import run


class Oracle:
    weights = "oracle"

    def __init__(self, labels):
        self.labels = labels

    def predict(self, paths):
        return [self.labels[p] for p in paths]


class Flaky(Oracle):
    def predict(self, paths):
        if len(paths) > 1 or paths[0].endswith("b.jpg"):
            raise RuntimeError("hỏng")
        return super().predict(paths)


def _data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    lab = {"images/a.jpg": "xin chào", "images/b.jpg": "việt nam", "images/c.jpg": "ok"}
    (d / "labels.txt").write_text("".join(f"{k}\t{v}\n" for k, v in lab.items()), encoding="utf-8")
    s = tmp_path / "splits"
    s.mkdir()
    (s / "val.txt").write_text("\n".join(lab) + "\n", encoding="utf-8")
    return d, s, {str(d / k): v for k, v in lab.items()}


def test_oracle_cer_zero_and_files(tmp_path):
    d, s, byabs = _data(tmp_path)
    out, m = run(Oracle(byabs), "oracle", "val", data=d, splits=s, out=tmp_path / "res")
    assert m["cer"] == 0 and m["exact"] == 1 and m["failed"] == 0
    assert {p.name for p in out.iterdir()} == {"meta.json", "metrics.json", "predictions.csv"}
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    for k in ("model", "weights", "command", "commit", "seed", "split_sha256", "hardware", "n"):
        assert k in meta
    assert len((out / "predictions.csv").read_text(encoding="utf-8").splitlines()) == 4


def test_failed_image_counted(tmp_path):
    d, s, byabs = _data(tmp_path)
    _, m = run(Flaky(byabs), "flaky", "val", data=d, splits=s, out=tmp_path / "res")
    assert m["failed"] == 1 and m["cer"] > 0


def test_limit(tmp_path):
    d, s, byabs = _data(tmp_path)
    _, m = run(Oracle(byabs), "o", "val", data=d, splits=s, out=tmp_path / "res", limit=2)
    assert m["n"] == 2
