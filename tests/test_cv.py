import pandas as pd
from src.train_baseline import load_data
from src.cross_validate import drop_leaks, run_cv


def make_hand(n_per_label=10):
    rows = []
    for i in range(n_per_label):
        rows.append((f"hàng đẹp giao nhanh hài lòng lần {i}", "Tốt"))
        rows.append((f"hàng hỏng thất vọng quá tệ lần {i}", "Tệ"))
        rows.append((f"cũng bình thường tạm được lần {i}", "Trung bình"))
    return pd.DataFrame(rows, columns=["comment", "label"])


def test_drop_leaks_removes_hand_labeled_sentences_from_train():
    train = pd.DataFrame({"text": ["a b c", "d e f"], "label": ["Tệ", "Tốt"]})
    hand = pd.DataFrame({"text": ["d e f"], "label": ["Tốt"]})
    out = drop_leaks(train, hand)
    assert list(out["text"]) == ["a b c"]


def test_run_cv_structure_and_pooled_predictions():
    train = load_data("sample_data.csv")
    hand = load_data_from_df(make_hand())
    res = run_cv(train, hand, use_hand=True, n_splits=5, weight=3, seed=0)
    assert len(res["fold_macro_f1"]) == 5
    assert len(res["y_true"]) == len(hand) == len(res["y_pred"])
    assert 0.0 <= res["accuracy"] <= 1.0 and 0.0 <= res["macro_f1"] <= 1.0


def test_run_cv_without_hand_labels_runs_too():
    train = load_data("sample_data.csv")
    hand = load_data_from_df(make_hand())
    res = run_cv(train, hand, use_hand=False, n_splits=5, weight=1, seed=0)
    assert len(res["fold_macro_f1"]) == 5


def load_data_from_df(df):
    from src.preprocess import clean_text
    out = df.copy()
    out["text"] = out["comment"].map(clean_text)
    return out
