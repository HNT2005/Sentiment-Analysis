import pytest
from src.train_baseline import train_on
from src.analyze import analyze


@pytest.fixture(scope="module")
def model():
    return train_on("sample_data.csv")


def test_analyze_returns_label_and_probabilities(model):
    r = analyze(model, "hàng đẹp giao nhanh rất hài lòng")
    assert r["label"] == "Tốt"
    assert set(r["probs"]) == {"Tệ", "Trung bình", "Tốt"}
    assert abs(sum(r["probs"].values()) - 1.0) < 1e-6
    assert r["sarcasm_hint"] is False


def test_sarcasm_hint_from_emoji(model):
    assert analyze(model, "giao nhanh ghê 🙂")["sarcasm_hint"] is True


def test_sarcasm_hint_from_phrase(model):
    assert analyze(model, "Hay ghê, 2 tuần mới tới")["sarcasm_hint"] is True


def test_empty_input_rejected(model):
    with pytest.raises(ValueError):
        analyze(model, "   ")


def test_short_text_is_low_confidence(model):
    r = analyze(model, "Kinh nhờ")
    assert r["low_confidence"] is True
    assert "ngắn" in r["reason"]


def test_low_max_probability_is_low_confidence(model):
    class Flat:
        classes_ = ["Tệ", "Trung bình", "Tốt"]

        def predict_proba(self, _):
            return [[0.40, 0.35, 0.25]]

    r = analyze(Flat(), "sản phẩm này dùng cũng được thôi mà")
    assert r["low_confidence"] is True
    assert "xác suất" in r["reason"]


def test_confident_long_text_is_not_flagged(model):
    r = analyze(model, "hàng đẹp giao nhanh rất hài lòng")
    assert r["low_confidence"] is False
    assert r["reason"] == ""
