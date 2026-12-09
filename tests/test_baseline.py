import pytest
from src.train_baseline import load_data, train_and_evaluate, predict


def test_load_data_rejects_unknown_label(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("comment,label\nhay,Xuất sắc\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_data(str(f))


def test_load_data_cleans_text():
    df = load_data("sample_data.csv")
    assert "ko" not in df["text"].str.split().explode().values
    assert set(df["label"]) == {"Tệ", "Trung bình", "Tốt"}


def test_train_returns_model_and_report(tmp_path):
    model, report = train_and_evaluate("sample_data.csv", test_size=0.3, seed=0)
    assert 0.0 <= report["accuracy"] <= 1.0
    assert "macro avg" in report


def test_predict_obvious_sentences():
    model, _ = train_and_evaluate("sample_data.csv", test_size=0.3, seed=0)
    assert predict(model, "hàng đẹp giao nhanh rất hài lòng") == "Tốt"
    assert predict(model, "hàng hỏng thất vọng quá tệ") == "Tệ"


def test_evaluate_on_external_test_set(tmp_path):
    from src.train_baseline import train_on, evaluate_on
    model = train_on("sample_data.csv")
    f = tmp_path / "test.csv"
    f.write_text(
        "comment,label,nhan_sao\n"
        "hàng đẹp giao nhanh rất hài lòng,Tốt,Tốt\n"
        "hàng hỏng thất vọng quá tệ,Tệ,Tệ\n"
        "hàng đẹp giao nhanh rất hài lòng nhé,Tệ,Tốt\n",
        encoding="utf-8")
    report, errors = evaluate_on(model, str(f))
    assert round(report["accuracy"], 2) == 0.67
    assert list(errors.columns) == ["comment", "label", "du_doan"]
    assert len(errors) == 1 and errors.iloc[0]["label"] == "Tệ"
