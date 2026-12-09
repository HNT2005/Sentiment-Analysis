"""Áp nhãn tay vào tập train, tạo du_lieu_train_sach.csv.

Chạy:  python -m scripts.apply_train_labels
       python -m scripts.apply_train_labels --train du_lieu_train_moi.csv --out du_lieu_train_sach.csv
Đọc  nhan_train_goc.csv, nhan_train_TV1/2/3.csv (trong data/) và file train.
Chỉ đổi nhãn của các câu đã được gán tay, các câu còn lại giữ nguyên.
"""
import argparse

import pandas as pd

from scripts.merge_train import normalize
from src.config import DATA_DIR, resolve_data

LABELS = ["Tệ", "Trung bình", "Tốt"]


def apply_labels(train: pd.DataFrame, master: pd.DataFrame, filled_parts):
    filled = pd.concat(filled_parts)
    filled["nhan_chuan"] = filled["nhan_chuan"].fillna("").astype(str).str.strip()
    if (filled["nhan_chuan"] == "").any():
        raise ValueError(f"Còn {(filled['nhan_chuan'] == '').sum()} dòng chưa gán nhãn")
    bad = set(filled["nhan_chuan"]) - set(LABELS)
    if bad:
        raise ValueError(f"Nhãn không hợp lệ: {bad}. Chỉ dùng {LABELS}")

    merged = master.merge(filled[["id", "nhan_chuan"]], on="id")
    new_label = {normalize(c): l for c, l in zip(merged["comment"], merged["nhan_chuan"])}
    old_label = {normalize(c): l for c, l in zip(merged["comment"], merged["nhan_sao"])}

    out = train[["comment", "label"]].copy()
    keys = out["comment"].map(normalize)
    labeled = keys.isin(new_label)
    changed = labeled & (keys.map(new_label) != out["label"])
    out.loc[labeled, "label"] = keys[labeled].map(new_label)
    stats = {
        "da_gan": int(labeled.sum()),
        "doi_nhan": int(changed.sum()),
        "bang_doi_nhan": pd.crosstab(merged["nhan_sao"], merged["nhan_chuan"]),
    }
    return out, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="du_lieu_train_moi.csv")
    parser.add_argument("--out", default="du_lieu_train_sach.csv")
    args = parser.parse_args()

    train = pd.read_csv(resolve_data(args.train), encoding="utf-8-sig").dropna(subset=["comment", "label"])
    master = pd.read_csv(DATA_DIR / "nhan_train_goc.csv", encoding="utf-8-sig")
    parts = [pd.read_csv(DATA_DIR / f"nhan_train_TV{i}.csv", encoding="utf-8-sig") for i in (1, 2, 3)]
    out, stats = apply_labels(train, master, parts)
    out.to_csv(DATA_DIR / args.out, index=False, encoding="utf-8-sig")
    print(f"Đã gán tay {stats['da_gan']} câu, trong đó {stats['doi_nhan']} câu đổi nhãn so với trước.")
    print("Hàng = nhãn theo sao cũ, cột = nhãn tay mới:")
    print(stats["bang_doi_nhan"])
    print(f"Đã lưu {len(out)} câu vào {args.out}")
    print(out["label"].value_counts())


if __name__ == "__main__":
    main()
