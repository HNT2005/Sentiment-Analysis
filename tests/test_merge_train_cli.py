import pandas as pd
from scripts.merge_train import run


def write(path, rows):
    pd.DataFrame(rows, columns=["comment", "label"]).to_csv(path, index=False, encoding="utf-8-sig")


def test_run_merges_several_extra_files_and_writes_out(tmp_path):
    write(tmp_path / "train.csv", [("app lag quá", "Tệ")])
    write(tmp_path / "e1.csv", [("giao diện đẹp dễ dùng", "Tốt"), ("app lag quá", "Tệ")])
    write(tmp_path / "e2.csv", [("nạp thẻ chậm quá tệ", "Tệ"), ("câu nằm trong test", "Tệ")])
    write(tmp_path / "test.csv", [("câu nằm trong test", "Tệ")])
    out = tmp_path / "moi.csv"
    merged, stats, out_path = run(
        train=str(tmp_path / "train.csv"),
        extra=[str(tmp_path / "e1.csv"), str(tmp_path / "e2.csv")],
        test=str(tmp_path / "test.csv"),
        out=str(out),
    )
    saved = pd.read_csv(out_path, encoding="utf-8-sig")
    assert list(saved["comment"]) == ["app lag quá", "giao diện đẹp dễ dùng", "nạp thẻ chậm quá tệ"]
    assert stats["them"] == 2 and stats["trung"] == 1 and stats["trung_test"] == 1
    assert len(merged) == 3
