"""Chỉnh độ "dám đoán" nhãn Trung bình mà không nhìn trước đáp án của phần đang chấm.

Mô hình hay bỏ sót Trung bình (recall thấp). Cách chỉnh: nhân xác suất của nhãn Trung bình
với một hệ số k >= 1 trước khi chọn nhãn có xác suất lớn nhất. k = 1 là mô hình gốc.

Để không tự chấm bài mình đã chỉnh, dùng kiểm định chéo lồng nhau:
  - vòng ngoài (5 phần): mỗi phần là tập chấm
  - vòng trong: chọn k chỉ bằng phần nhãn tay còn lại, rồi áp k đó lên phần đang chấm

Chạy:  python -m src.tune_threshold du_lieu_train_sach.csv tap_test_chuan.csv
       python -m src.tune_threshold du_lieu_train_sach.csv tap_test_chuan.csv 5   (nhãn tay nặng gấp 5)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold

from src.train_baseline import LABELS, build_model, load_data

TARGET = "Trung bình"
DEFAULT_GRID = [float(round(x, 2)) for x in np.arange(1.0, 4.01, 0.25)]


def apply_bias(probs, classes, factor, target=TARGET):
    probs = np.array(probs, dtype=float)
    probs[:, list(classes).index(target)] *= factor
    return np.array(classes)[probs.argmax(axis=1)]


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)


def choose_factor(probs, y_true, classes, grid):
    """Hệ số cho macro-F1 cao nhất; nếu hòa thì lấy hệ số nhỏ nhất (ít can thiệp nhất)."""
    best_k, best_score = None, -1.0
    for k in sorted(grid):
        score = macro_f1(y_true, apply_bias(probs, classes, k))
        if score > best_score + 1e-12:
            best_k, best_score = k, score
    return best_k


def drop_leaks(train: pd.DataFrame, hand: pd.DataFrame) -> pd.DataFrame:
    return train[~train["text"].isin(set(hand["text"]))].reset_index(drop=True)


def _fit_proba(train, hand_tr, texts_te, weight):
    x = list(train["text"]) + list(hand_tr["text"])
    y = list(train["label"]) + list(hand_tr["label"])
    w = np.array([1.0] * len(train) + [float(weight)] * len(hand_tr))
    model = build_model().fit(x, y, clf__sample_weight=w)
    return model.predict_proba(list(texts_te)), model.classes_


def nested_cv(train, hand, grid=None, n_splits=5, inner_splits=4, weight=1.0, seed=42):
    grid = grid or DEFAULT_GRID
    train = drop_leaks(train, hand)
    hand = hand.reset_index(drop=True)
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_true, pred_goc, pred_dc, factors = [], [], [], []
    for tr_idx, te_idx in outer.split(hand["text"], hand["label"]):
        hand_tr = hand.iloc[tr_idx].reset_index(drop=True)
        inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
        oof = np.zeros((len(hand_tr), len(LABELS)))
        classes = None
        for in_tr, in_te in inner.split(hand_tr["text"], hand_tr["label"]):
            p, classes = _fit_proba(train, hand_tr.iloc[in_tr], hand_tr["text"].iloc[in_te], weight)
            oof[in_te] = p
        k = choose_factor(oof, hand_tr["label"], classes, grid)
        p_te, classes = _fit_proba(train, hand_tr, hand["text"].iloc[te_idx], weight)
        y_true += list(hand["label"].iloc[te_idx])
        pred_goc += list(apply_bias(p_te, classes, 1.0))
        pred_dc += list(apply_bias(p_te, classes, k))
        factors.append(k)
    return {
        "y_true": y_true, "pred_goc": pred_goc, "pred_dieu_chinh": pred_dc,
        "he_so_tung_phan": factors,
        "macro_f1_goc": macro_f1(y_true, pred_goc),
        "macro_f1_dieu_chinh": macro_f1(y_true, pred_dc),
    }


def recommend_factor(train, hand, grid=None, n_splits=5, weight=1.0, seed=42):
    """Hệ số dùng cho demo: chọn trên dự đoán out-of-fold của toàn bộ nhãn tay."""
    grid = grid or DEFAULT_GRID
    train = drop_leaks(train, hand)
    hand = hand.reset_index(drop=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros((len(hand), len(LABELS)))
    classes = None
    for tr_idx, te_idx in skf.split(hand["text"], hand["label"]):
        p, classes = _fit_proba(train, hand.iloc[tr_idx], hand["text"].iloc[te_idx], weight)
        oof[te_idx] = p
    return choose_factor(oof, hand["label"], classes, grid)


def _row(name, y_true, y_pred):
    rep = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "Cách": name,
        "Accuracy": round(accuracy_score(y_true, y_pred), 3),
        "Macro-F1": round(macro_f1(y_true, y_pred), 3),
        "F1 Tệ": round(rep["Tệ"]["f1-score"], 3),
        "F1 Trung bình": round(rep[TARGET]["f1-score"], 3),
        "Recall TB": round(rep[TARGET]["recall"], 3),
        "Precision TB": round(rep[TARGET]["precision"], 3),
        "F1 Tốt": round(rep["Tốt"]["f1-score"], 3),
    }


def main():
    train_path = sys.argv[1] if len(sys.argv) > 1 else "du_lieu_train_sach.csv"
    hand_path = sys.argv[2] if len(sys.argv) > 2 else "tap_test_chuan.csv"
    weight = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    train, hand = load_data(train_path), load_data(hand_path)

    res = nested_cv(train, hand, weight=weight)
    rows = [_row("Gốc (k = 1)", res["y_true"], res["pred_goc"]),
            _row("Đã chỉnh hệ số Trung bình", res["y_true"], res["pred_dieu_chinh"])]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nHệ số k được chọn ở từng phần:", res["he_so_tung_phan"])
    print("Hệ số đề xuất cho demo:", recommend_factor(train, hand, weight=weight))


if __name__ == "__main__":
    main()
