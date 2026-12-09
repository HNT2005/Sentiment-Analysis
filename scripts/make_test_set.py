"""Tách tập test (để 3 thành viên gán nhãn tay) ra khỏi dữ liệu train.

Chạy:  python -m scripts.make_test_set du_lieu_playstore.csv
Tạo ra (trong thư mục data/):
  nhan_TV1.csv, nhan_TV2.csv, nhan_TV3.csv  -> mỗi người điền cột nhan_chuan
  tap_test_goc.csv                         -> bản gốc kèm nhãn theo số sao (giữ lại, đừng gửi ai)
  du_lieu_train.csv                        -> phần còn lại, dùng để train
"""
import sys

import numpy as np
import pandas as pd

from src.config import DATA_DIR, resolve_data

LABELS = ["Tệ", "Trung bình", "Tốt"]


def split_test_train(df: pd.DataFrame, per_label: int = 100, seed: int = 42):
    df = df.drop_duplicates(subset="comment").reset_index(drop=True)
    picked = []
    for label in LABELS:
        group = df[df["label"] == label]
        picked.append(group.sample(n=min(per_label, len(group)), random_state=seed))
    test = pd.concat(picked).sample(frac=1, random_state=seed)  # trộn nhãn
    train = df.drop(test.index).reset_index(drop=True)
    test = test.reset_index(drop=True)
    test.insert(0, "id", np.arange(1, len(test) + 1))
    test = test.rename(columns={"label": "nhan_sao"})
    return test[["id", "comment", "nhan_sao"]], train


def assign_to_members(test: pd.DataFrame, n_members: int = 3):
    chunks = np.array_split(np.arange(len(test)), n_members)
    return [test.iloc[idx][["id", "comment"]].assign(nhan_chuan="") for idx in chunks]


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "du_lieu_playstore.csv"
    df = pd.read_csv(resolve_data(src), encoding="utf-8-sig")
    test, train = split_test_train(df)
    for i, part in enumerate(assign_to_members(test, 3), start=1):
        part.to_csv(DATA_DIR / f"nhan_TV{i}.csv", index=False, encoding="utf-8-sig")
    test.to_csv(DATA_DIR / "tap_test_goc.csv", index=False, encoding="utf-8-sig")
    train.to_csv(DATA_DIR / "du_lieu_train.csv", index=False, encoding="utf-8-sig")
    print(f"Tập test: {len(test)} câu\n{test['nhan_sao'].value_counts()}")
    print(f"Tập train: {len(train)} câu")
    print("Đã tạo nhan_TV1.csv, nhan_TV2.csv, nhan_TV3.csv để gán nhãn.")


if __name__ == "__main__":
    main()
