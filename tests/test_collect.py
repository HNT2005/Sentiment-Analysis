import pandas as pd
from scripts.collect_playstore import star_to_label, build_dataframe, save_csv


def test_star_to_label():
    assert [star_to_label(s) for s in (1, 2, 3, 4, 5)] == \
        ["Tệ", "Tệ", "Trung bình", "Tốt", "Tốt"]


def test_build_dataframe_filters_short_duplicate_and_drops_username():
    raw = [
        {"content": "Ứng dụng dùng rất tiện, giao diện đẹp", "score": 5, "userName": "A"},
        {"content": "Ứng dụng dùng rất tiện, giao diện đẹp", "score": 5, "userName": "B"},
        {"content": "ok", "score": 5, "userName": "C"},
        {"content": "Hay lag, thông báo toàn lỗi thất vọng", "score": 1, "userName": "D"},
        {"content": None, "score": 3, "userName": "E"},
    ]
    df = build_dataframe(raw)
    assert list(df.columns) == ["comment", "label"]
    assert list(df["label"]) == ["Tốt", "Tệ"]


def test_save_csv_roundtrip(tmp_path):
    df = pd.DataFrame({"comment": ["hay quá đi"], "label": ["Tốt"]})
    path = tmp_path / "out.csv"
    save_csv(df, str(path))
    assert pd.read_csv(path, encoding="utf-8-sig").iloc[0]["label"] == "Tốt"
