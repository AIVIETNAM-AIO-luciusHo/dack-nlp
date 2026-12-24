from src.report import data


def test_assignment_rows_complete():
    rows = data.assignment_rows(data.parse_final_table())
    assert len(rows) == 6 and all(r["cer"] is not None and r["n"] == 3518 for r in rows)
    best = min(rows, key=lambda r: r["cer"])
    assert best["name"] == "PaddleOCRv6 fine-tune"


def test_val_vs_test_and_errors():
    vt = data.val_vs_test()
    assert {"PaddleOCR fine-tune", "VietOCR fine-tune"} <= {r["name"] for r in vt}
    errs = data.error_table()
    assert errs[0]["name"].startswith("PaddleOCR gốc") and errs[0]["Tổng"] > 0
    assert data.leak_summary()
