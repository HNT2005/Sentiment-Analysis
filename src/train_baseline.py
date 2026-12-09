"""Baseline: TF-IDF + Logistic Regression, 3 nhãn Tệ / Trung bình / Tốt.

Chạy:  python -m src.train_baseline du_lieu_train_moi.csv tap_test_chuan.csv
       (tên file ngắn được hiểu là file trong thư mục data/)
Lưu:   models/model_baseline.joblib và reports/loi_du_doan.csv
"""
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import ERRORS_PATH, MODEL_PATH, MODELS_DIR, REPORTS_DIR, resolve_data
from src.preprocess import clean_text

LABELS = ["Tệ", "Trung bình", "Tốt"]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(resolve_data(path), encoding="utf-8").dropna(subset=["comment", "label"])
    df["label"] = df["label"].str.strip()
    bad = set(df["label"]) - set(LABELS)
    if bad:
        raise ValueError(f"Nhãn không hợp lệ: {bad}. Chỉ dùng {LABELS}")
    df["text"] = df["comment"].map(clean_text)
    return df.drop_duplicates(subset="text")


def build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def train_and_evaluate(path: str, test_size: float = 0.2, seed: int = 42):
    df = load_data(path)
    x_tr, x_te, y_tr, y_te = train_test_split(
        df["text"], df["label"], test_size=test_size,
        random_state=seed, stratify=df["label"])
    model = build_model().fit(x_tr, y_tr)
    pred = model.predict(x_te)
    report = classification_report(y_te, pred, labels=LABELS,
                                   output_dict=True, zero_division=0)
    print(classification_report(y_te, pred, labels=LABELS, zero_division=0))
    print("Confusion matrix (hàng = thật, cột = dự đoán):")
    print(pd.DataFrame(confusion_matrix(y_te, pred, labels=LABELS),
                       index=LABELS, columns=LABELS))
    return model, report


def train_on(path: str) -> Pipeline:
    """Train trên toàn bộ file (dùng khi đã có tập test riêng)."""
    df = load_data(path)
    return build_model().fit(df["text"], df["label"])


def evaluate_on(model, test_path: str):
    """Chấm trên tập test riêng (tap_test_chuan.csv). Trả về (report, bảng câu sai)."""
    df = load_data(test_path)
    pred = model.predict(df["text"])
    print(classification_report(df["label"], pred, labels=LABELS, zero_division=0))
    print("Confusion matrix (hàng = thật, cột = dự đoán):")
    print(pd.DataFrame(confusion_matrix(df["label"], pred, labels=LABELS),
                       index=LABELS, columns=LABELS))
    report = classification_report(df["label"], pred, labels=LABELS,
                                   output_dict=True, zero_division=0)
    wrong = df.assign(du_doan=pred)
    wrong = wrong[wrong["label"] != wrong["du_doan"]][["comment", "label", "du_doan"]]
    return report, wrong.reset_index(drop=True)


def predict(model, comment: str) -> str:
    return model.predict([clean_text(comment)])[0]


if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "sample_data.csv"
    if len(sys.argv) > 2:  # python train_baseline.py du_lieu_train.csv tap_test_chuan.csv
        model = train_on(data_path)
        _, wrong = evaluate_on(model, sys.argv[2])
        REPORTS_DIR.mkdir(exist_ok=True)
        wrong.to_csv(ERRORS_PATH, index=False, encoding="utf-8-sig")
        print(f"\nĐã lưu {len(wrong)} câu đoán sai vào reports/{ERRORS_PATH.name}")
    else:
        model, _ = train_and_evaluate(data_path)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Đã lưu models/{MODEL_PATH.name}")
    while True:
        line = input("\nNhập bình luận (Enter để thoát): ")
        if not line:
            break
        print("->", predict(model, line))
