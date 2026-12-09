import pandas as pd
from scripts.merge_train import merge_train, looks_english


def df(rows):
    return pd.DataFrame(rows, columns=["comment", "label"])


def test_looks_english():
    assert looks_english("My account was disabled even though I didn't do anything wrong.")
    assert not looks_english("ko làm gì cũng bị đình chỉ")
    assert not looks_english("ko lam gi cung bi dinh chi tai khoan")


def test_merge_drops_duplicates_test_and_english():
    train = df([("app lag quá", "Tệ")])
    extra = df([
        ("app lag quá", "Tệ"),                 # trùng train
        ("  App LAG quá ", "Tệ"),              # trùng train sau khi chuẩn hóa
        ("giao diện đẹp dễ dùng", "Tốt"),      # hợp lệ
        ("giao diện đẹp dễ dùng", "Tốt"),      # trùng trong extra
        ("câu này nằm trong tập test", "Tệ"),  # trùng test
        ("My account was disabled for no reason", "Tệ"),  # tiếng Anh
    ])
    test = df([("câu này nằm trong tập test", "Tệ")])
    merged, stats = merge_train(train, extra, test)
    assert list(merged["comment"]) == ["app lag quá", "giao diện đẹp dễ dùng"]
    assert list(merged.columns) == ["comment", "label"]
    assert stats == {"them": 1, "trung": 3, "trung_test": 1, "tieng_anh": 1}
