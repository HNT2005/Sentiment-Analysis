import numpy as np
import pandas as pd
from src.tune_threshold import apply_bias, choose_factor, nested_cv

CLASSES = ["Tệ", "Trung bình", "Tốt"]


def test_apply_bias_raises_chance_of_target_class():
    probs = np.array([[0.5, 0.3, 0.2]])
    assert apply_bias(probs, CLASSES, 1.0)[0] == "Tệ"
    assert apply_bias(probs, CLASSES, 2.0)[0] == "Trung bình"


def test_choose_factor_picks_smallest_factor_that_fixes_underprediction():
    probs = np.array([[0.45, 0.40, 0.15]] * 10 + [[0.8, 0.1, 0.1]] * 10 + [[0.1, 0.1, 0.8]] * 10)
    y = ["Trung bình"] * 10 + ["Tệ"] * 10 + ["Tốt"] * 10
    assert choose_factor(probs, y, CLASSES, [1.0, 1.25, 1.5, 2.0]) == 1.25


def make_text_df(n, offset=0):
    rows = []
    for i in range(n):
        rows.append((f"hàng đẹp giao nhanh hài lòng {i + offset}", "Tốt"))
        rows.append((f"hàng hỏng thất vọng quá tệ {i + offset}", "Tệ"))
        rows.append((f"cũng bình thường tạm được {i + offset}", "Trung bình"))
    return pd.DataFrame(rows, columns=["text", "label"])


def test_nested_cv_returns_aligned_predictions_and_factors():
    train, hand = make_text_df(20), make_text_df(10, offset=1000)
    res = nested_cv(train, hand, grid=[1.0, 1.5, 2.0], n_splits=5, inner_splits=3, seed=0)
    assert len(res["y_true"]) == len(hand) == len(res["pred_goc"]) == len(res["pred_dieu_chinh"])
    assert len(res["he_so_tung_phan"]) == 5
    assert all(f in [1.0, 1.5, 2.0] for f in res["he_so_tung_phan"])
    assert 0.0 <= res["macro_f1_goc"] <= 1.0 and 0.0 <= res["macro_f1_dieu_chinh"] <= 1.0
