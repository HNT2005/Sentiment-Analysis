"""Chọn các câu trong tập train cần gán lại nhãn tay và chia cho 3 thành viên.

Chạy:  python -m scripts.make_train_labeling
       python -m scripts.make_train_labeling --train du_lieu_train_moi.csv --n-trung-binh 200 --n-khac 50
Chọn:
  - các câu đang mang nhãn Trung bình (nguồn từ 3 sao, nhiễu nhất)
  - một ít câu nhãn Tệ/Tốt có từ "nhưng", "tuy", "hơi", "tạm" (hay là Trung bình thật)
Tạo trong data/:
  nhan_train_TV1.csv, nhan_train_TV2.csv, nhan_train_TV3.csv -> mỗi người điền cột nhan_chuan
  nhan_train_goc.csv                                          -> bản gốc, giữ lại, đừng gửi ai
"""
import argparse
import re

import numpy as np
import pandas as pd

from src.config import DATA_DIR, resolve_data

HEDGE = re.compile(r"\b(?:nhưng|tuy|hơi|tạm)\b", re.IGNORECASE)


def select_for_labeling(train: pd.DataFrame, n_trung_binh=200, n_khac=50, seed=42) -> pd.DataFrame:
    trung = train[train["label"] == "Trung bình"]
    trung = trung.sample(n=min(n_trung_binh, len(trung)), random_state=seed)
    khac = train[(train["label"] != "Trung bình") & train["comment"].str.contains(HEDGE)]
    khac = khac.sample(n=min(n_khac, len(khac)), random_state=seed)
    sel = pd.concat([trung, khac]).sample(frac=1, random_state=seed).reset_index(drop=True)
    sel.insert(0, "id", np.arange(1, len(sel) + 1))
    return sel.rename(columns={"label": "nhan_sao"})[["id", "comment", "nhan_sao"]]


def split_members(sel: pd.DataFrame, n_members=3):
    chunks = np.array_split(np.arange(len(sel)), n_members)
    return [sel.iloc[idx][["id", "comment"]].assign(nhan_chuan="") for idx in chunks]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="du_lieu_train_moi.csv")
    parser.add_argument("--n-trung-binh", type=int, default=200)
    parser.add_argument("--n-khac", type=int, default=50)
    args = parser.parse_args()

    train = pd.read_csv(resolve_data(args.train), encoding="utf-8-sig").dropna(subset=["comment", "label"])
    sel = select_for_labeling(train, args.n_trung_binh, args.n_khac)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for i, part in enumerate(split_members(sel, 3), start=1):
        part.to_csv(DATA_DIR / f"nhan_train_TV{i}.csv", index=False, encoding="utf-8-sig")
    sel.to_csv(DATA_DIR / "nhan_train_goc.csv", index=False, encoding="utf-8-sig")
    print(f"Chọn {len(sel)} câu để gán lại nhãn, chia cho 3 người (khoảng {len(sel) // 3} câu mỗi người).")
    print(sel["nhan_sao"].value_counts())


if __name__ == "__main__":
    main()
