"""Gộp dữ liệu thêm vào tập train, loại câu trùng, câu thuộc tập test và câu tiếng Anh.

Chạy:  python -m scripts.merge_train
Đọc (trong data/)  du_lieu_train.csv, du_lieu_them.csv, tap_test_chuan.csv
Tạo  du_lieu_train_moi.csv (file train cũ giữ nguyên để so sánh điểm).
"""
import re

import pandas as pd

from src.config import DATA_DIR

ENGLISH_WORDS = {
    "the", "my", "and", "is", "are", "was", "were", "this", "that", "it", "i", "you",
    "not", "to", "of", "for", "with", "in", "on", "but", "have", "has", "can", "cant",
    "don't", "didn't", "even", "though", "app", "account", "please", "why", "so", "very",
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def looks_english(text: str) -> bool:
    words = re.findall(r"[a-z']+", normalize(text))
    if len(words) < 3:
        return False
    hits = sum(w in ENGLISH_WORDS for w in words)
    return hits >= 2 and hits / len(words) >= 0.3


def merge_train(train: pd.DataFrame, extra: pd.DataFrame, test: pd.DataFrame):
    seen = set(train["comment"].map(normalize))
    test_keys = set(test["comment"].map(normalize))
    stats = {"them": 0, "trung": 0, "trung_test": 0, "tieng_anh": 0}
    rows = []
    for comment, label in zip(extra["comment"], extra["label"]):
        key = normalize(comment)
        if key in test_keys:
            stats["trung_test"] += 1
        elif looks_english(comment):
            stats["tieng_anh"] += 1
        elif key in seen:
            stats["trung"] += 1
        else:
            seen.add(key)
            rows.append({"comment": comment, "label": label})
            stats["them"] += 1
    merged = pd.concat([train[["comment", "label"]], pd.DataFrame(rows, columns=["comment", "label"])],
                       ignore_index=True)
    return merged, stats


def main():
    read = lambda p: pd.read_csv(p, encoding="utf-8-sig").dropna(subset=["comment", "label"])
    train, extra, test = read(DATA_DIR / "du_lieu_train.csv"), read(DATA_DIR / "du_lieu_them.csv"), read(DATA_DIR / "tap_test_chuan.csv")
    merged, stats = merge_train(train, extra, test)
    merged.to_csv(DATA_DIR / "du_lieu_train_moi.csv", index=False, encoding="utf-8-sig")
    print(f"Train cũ: {len(train)} câu | dữ liệu thêm: {len(extra)} câu")
    print(f"Thêm được: {stats['them']} | trùng: {stats['trung']} | "
          f"trùng tập test: {stats['trung_test']} | tiếng Anh: {stats['tieng_anh']}")
    print(f"Đã lưu {len(merged)} câu vào du_lieu_train_moi.csv")
    print(merged["label"].value_counts())


if __name__ == "__main__":
    main()
