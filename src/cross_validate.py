"""Kiểm định chéo 5 phần: mô hình học từ train + 4 phần nhãn tay, chấm trên phần còn lại.

Chạy:  python -m src.cross_validate du_lieu_train_moi.csv tap_test_chuan.csv
       python -m src.cross_validate du_lieu_train_moi.csv tap_test_chuan.csv 5   (nhãn tay nặng gấp 5)
So sánh hai cách trên CÙNG các phần chấm:
  (A) chỉ học từ train (nhãn theo số sao)
  (B) học từ train + nhãn tay của các phần còn lại
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.train_baseline import LABELS, build_model, load_data


def drop_leaks(train: pd.DataFrame, hand: pd.DataFrame) -> pd.DataFrame:
    """Bỏ khỏi train mọi câu đã nằm trong tập nhãn tay, tránh học đúng câu bị chấm."""
    return train[~train["text"].isin(set(hand["text"]))].reset_index(drop=True)


def run_cv(train, hand, use_hand=True, n_splits=5, weight=1.0, seed=42):
    train = drop_leaks(train, hand)
    hand = hand.reset_index(drop=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_true, y_pred, fold_scores = [], [], []
    for tr_idx, te_idx in skf.split(hand["text"], hand["label"]):
        x, y = list(train["text"]), list(train["label"])
        w = [1.0] * len(train)
        if use_hand:
            x += list(hand["text"].iloc[tr_idx])
            y += list(hand["label"].iloc[tr_idx])
            w += [float(weight)] * len(tr_idx)
        model = build_model().fit(x, y, clf__sample_weight=np.array(w))
        pred = model.predict(hand["text"].iloc[te_idx])
        truth = hand["label"].iloc[te_idx]
        fold_scores.append(f1_score(truth, pred, labels=LABELS, average="macro", zero_division=0))
        y_true += list(truth)
        y_pred += list(pred)
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "fold_macro_f1": fold_scores,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "f1_per_class": dict(zip(LABELS, f1_score(y_true, y_pred, labels=LABELS,
                                                  average=None, zero_division=0))),
    }


def main():
    train_path = sys.argv[1] if len(sys.argv) > 1 else "du_lieu_train.csv"
    hand_path = sys.argv[2] if len(sys.argv) > 2 else "tap_test_chuan.csv"
    weight = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    train, hand = load_data(train_path), load_data(hand_path)
    rows = []
    for name, use_hand in [("A: chỉ train (nhãn sao)", False),
                           (f"B: train + nhãn tay (nặng x{weight:g})", True)]:
        r = run_cv(train, hand, use_hand=use_hand, weight=weight)
        f = np.array(r["fold_macro_f1"])
        rows.append({
            "Cách": name,
            "Accuracy": round(r["accuracy"], 3),
            "Macro-F1": round(r["macro_f1"], 3),
            "F1 Tệ": round(r["f1_per_class"]["Tệ"], 3),
            "F1 Trung bình": round(r["f1_per_class"]["Trung bình"], 3),
            "F1 Tốt": round(r["f1_per_class"]["Tốt"], 3),
            "Macro-F1 mỗi phần (TB ± độ lệch)": f"{f.mean():.3f} ± {f.std():.3f}",
        })
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
