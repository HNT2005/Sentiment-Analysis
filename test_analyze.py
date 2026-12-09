import pytest
from train_baseline import train_on
from analyze import analyze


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
