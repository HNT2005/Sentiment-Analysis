"""Gộp dữ liệu thêm vào tập train, loại câu trùng, câu thuộc tập test và câu tiếng Anh.

Chạy (mặc định):
    python -m scripts.merge_train
Chọn file (tên ngắn thì tự tìm trong data/), có thể gộp nhiều file thêm cùng lúc:
    python -m scripts.merge_train --extra du_lieu_them.csv du_lieu_nhom_train.csv --out du_lieu_train_moi.csv
Các tham số: --train, --extra (một hoặc nhiều file), --test, --out
File train cũ không bị sửa, kết quả ghi ra file mới để so sánh điểm.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, resolve_data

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


def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig").dropna(subset=["comment", "label"])


def run(train="du_lieu_train.csv", extra=("du_lieu_them.csv",),
        test="tap_test_chuan.csv", out="du_lieu_train_moi.csv"):
    """Gộp một hoặc nhiều file thêm vào train. Trả về (merged, stats, đường dẫn file ra)."""
    if isinstance(extra, (str, Path)):
        extra = [extra]
    train_df = read_csv(resolve_data(train))
    extra_df = pd.concat([read_csv(resolve_data(e)) for e in extra], ignore_index=True)
    test_df = read_csv(resolve_data(test))
    merged, stats = merge_train(train_df, extra_df, test_df)
    out_path = Path(out) if Path(out).is_absolute() else DATA_DIR / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False, encoding="utf-8-sig")
    stats["train_cu"] = len(train_df)
    stats["du_lieu_them"] = len(extra_df)
    return merged, stats, out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--train", default="du_lieu_train.csv")
    parser.add_argument("--extra", nargs="+", default=["du_lieu_them.csv"])
    parser.add_argument("--test", default="tap_test_chuan.csv")
    parser.add_argument("--out", default="du_lieu_train_moi.csv")
    args = parser.parse_args()

    merged, stats, out_path = run(args.train, args.extra, args.test, args.out)
    print(f"Train cũ: {stats['train_cu']} câu | dữ liệu thêm: {stats['du_lieu_them']} câu")
    print(f"Thêm được: {stats['them']} | trùng: {stats['trung']} | "
          f"trùng tập test: {stats['trung_test']} | tiếng Anh: {stats['tieng_anh']}")
    print(f"Đã lưu {len(merged)} câu vào {out_path.name}")
    print(merged["label"].value_counts())


if __name__ == "__main__":
    main()